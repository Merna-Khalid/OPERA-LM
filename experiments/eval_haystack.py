"""Byte-level Needle-in-a-Haystack (Passkey Retrieval & Shannon Bit-Retention)
benchmark for OPERA and Transformer checkpoints.

Evaluates both live mid-training base checkpoints (including *_train_ckpt.pt
and opera_milestone_step*.pt) and finished CPT/SFT/HF-export/Transformer runs
across context lengths from 256 to 16,384 bytes (16x a 1,024-byte horizon).

For every (context_length L, needle_depth d) cell, each trial builds a matched
pair of EXACT-length byte sequences (len == L):
  1. with_needle: filler prose + passkey needle placed at fractional depth d +
     query ending with the target `digits`-byte passkey at [L - digits : L].
  2. no_needle:   the exact needle bytes replaced by an equal-byte-length slice
     of neutral filler prose, keeping every target index identical.

Metrics reported per (L, d) cell:
  - needle_bpb:    mean conditional cross-entropy (bits/byte) on target passkey
  - baseline_bpb:  mean conditional cross-entropy on matched no-needle control
  - bits_retained: mean NLL_no_needle - NLL_with_needle in bits
                   (out of log2(10^digits) = 16.61 bits for 5 digits)
  - exact_acc:     greedy autoregressive exact match on all `digits` bytes
  - digit_acc:     greedy autoregressive per-digit accuracy

Usage:
  python experiments/eval_haystack.py --selftest

  python experiments/eval_haystack.py \\
      --arms live=fw_d1024_L11_r62_v11 \\
      --lengths 256 512 1024 2048 4096 8192 16384 \\
      --depths 0.1 0.3 0.5 0.7 0.9 --trials 8 \\
      --triton-v3 --device cuda --out /tmp/flagship_haystack

  python experiments/eval_haystack.py \\
      --arms r20=fw_d1024_L11_r62_v11:/path/to/opera_milestone_step273668.pt \\
             live=fw_d1024_L11_r62_v11 \\
      --distractor-needles 3 --lengths 512 1024 2048 4096 --device cuda
"""
import argparse
import inspect
import json
import math
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'opera-chat'))

from arm_utils import OUT, _model_kwargs                         # noqa: E402
from opera_lm.reprs import BYTE_OFFSET, encode_bytes             # noqa: E402

# 24 diverse encyclopedic English paragraphs across distinct domains.
# Strictly contains ZERO 5-digit numbers so filler never collides with passkeys.
_FILLER_PARAGRAPHS = [
    (
        "Astronomers classify stars by spectral type based on surface temperature "
        "and absorption lines visible through diffraction gratings. Cooler red "
        "dwarfs radiate primarily in the infrared band and burn hydrogen slowly, "
        "while hotter blue giants fuse heavier elements within far shorter lifespans."
    ),
    (
        "Coastal kelp forests form dense underwater canopies that dampen wave "
        "energy and shelter juvenile fish along temperate shorelines. Nutrient "
        "upwelling driven by offshore winds supplies the dissolved nitrates and "
        "phosphates that sustain rapid seasonal blade growth near sunlit depths."
    ),
    (
        "Roman engineers constructed semicircular masonry arches that redirected "
        "vertical loads outward into heavy stone piers and buttresses. By packing "
        "wedge-shaped voussoirs snugly around a temporary wooden centering frame, "
        "builders spanned wide valleys and carried aqueduct channels across rough terrain."
    ),
    (
        "Botanists distinguish vascular plants by specialized xylem vessels that "
        "lift water upward from roots and phloem conduits that transport dissolved "
        "sugars outward from leaves. Stomatal pores along the lower epidermis open "
        "and close in response to humidity, light intensity, and internal leaf pressure."
    ),
    (
        "Oceanic trenches develop along convergent tectonic boundaries where a "
        "dense oceanic plate bends downward beneath a lighter continental margin. "
        "High hydrostatic pressure and perpetual darkness confine trench ecosystems "
        "to slow-moving scavengers, tube worms, and barophilic microbes."
    ),
    (
        "Metamorphic rocks record shifts in temperature and directed pressure deep "
        "within mountain belts. Fine-grained shale recrystallizes into layered slate, "
        "schist, and banded gneiss as flat mica crystals align perpendicular to the "
        "dominant axis of crustal compression."
    ),
    (
        "Classical string luthiers carve spruce soundboards with graduated arches "
        "so that vibrational modes couple efficiently across the bridge and soundpost. "
        "Seasoned maple ribs and backs reflect internal air resonances while resisting "
        "the sustained longitudinal tension exerted by tuned strings."
    ),
    (
        "Early celestial navigators measured the altitude of Polaris or the noon "
        "sun above the horizon using wooden cross-staffs and brass astrolabes. "
        "Comparing local solar noon against a stable marine chronometer later "
        "enabled sailors to determine east-west longitude with far greater reliability."
    ),
    (
        "Bloomery ironworkers heated crushed ore together with hardwood charcoal "
        "inside clay furnaces ventilated by leather bellows. Reducing gases stripped "
        "oxygen away from the mineral grains, leaving a spongy metallic bloom that "
        "smiths hammered repeatedly to expel trapped glassy slag."
    ),
    (
        "Movable metal type required a durable alloy that expanded slightly upon "
        "solidification to capture sharp letterform corners inside copper matrices. "
        "Blends of lead, tin, and antimony melted at modest furnace temperatures and "
        "withstood thousands of dampened rag-paper impressions on screw presses."
    ),
    (
        "Cumulonimbus clouds build vertically when warm, humid air rises rapidly "
        "through cooler layers aloft and condenses latent heat along the updraft. "
        "Ice crystals colliding with soft graupel pellets inside turbulent cells "
        "separate electrical charges that eventually discharge as lightning."
    ),
    (
        "Optical prisms disperse collimated white light into continuous spectra "
        "because glass exhibits slightly different refractive indices at shorter "
        "and longer wavelengths. Achromatic doublets pair crown and flint lenses so "
        "that blue and red rays converge tightly toward a single focal plane."
    ),
    (
        "Historical linguists reconstruct ancestral vocabulary by cataloging regular "
        "sound correspondences among related sister languages. Systematic shifts in "
        "consonant voicing or vowel length leave traceable patterns across verb stems, "
        "kinship terms, and everyday household nouns."
    ),
    (
        "Beech and maple woodlands shed broad leaves each autumn after withdrawing "
        "soluble chlorophyll pigments back into twigs and storage roots. Revealed "
        "carotenoids and newly synthesized anthocyanins tint the canopy amber and "
        "crimson before corky abscission layers sever each petiole cleanly."
    ),
    (
        "Suspension bridges hang flexible roadways from parabolic cables draped "
        "over tall slender towers and anchored into massive concrete blocks. Under "
        "uniform deck weight, the cable curve distributes horizontal tension evenly "
        "while vertical suspenders transfer passing vehicle loads upward."
    ),
    (
        "Geothermal springs emerge where meteoric rainwater percolates down deep "
        "fractures, warms near shallow magma bodies, and ascends buoyantly to the "
        "surface. Dissolved silica and calcium carbonate precipitate around vents, "
        "gradually terracing pale mineral basins along gentle hillside slopes."
    ),
    (
        "Cartographers flatten curved planetary surfaces onto planar sheets using "
        "cylindrical, conic, or azimuthal projection formulas. Each geometric mapping "
        "preserves selected properties such as local angles, compass bearings, or "
        "relative land areas while distorting other relationships near map edges."
    ),
    (
        "Ceramic glazes fuse finely ground quartz, feldspar, and limestone fluxes "
        "into vitreous coatings inside high-temperature kilns. Trace oxides of iron, "
        "cobalt, or copper alter both color and surface sheen depending on whether "
        "the kiln atmosphere remains oxidizing or oxygen-poor during cooling."
    ),
    (
        "Estuarine wetlands mix freshwater river discharge with saline tidal inflow "
        "twice daily, creating shifting salinity gradients along muddy flats. "
        "Cordgrass roots trap suspended silt particles and buffer neighboring upland "
        "meadows against storm surges and gradual shoreline erosion."
    ),
    (
        "Mechanical escapements regulate pendulum and balance-wheel clocks by "
        "releasing stored spring or weight energy in crisp, measured impulses. "
        "Low-friction jewel bearings and temperature-compensated hairsprings reduce "
        "rate drift caused by seasonal changes in ambient workshop warmth."
    ),
    (
        "Mycorrhizal fungi weave microscopic hyphal networks through forest soil, "
        "exchanging absorbed phosphorus and trace minerals for plant-derived sugars. "
        "These mutualistic linkages enlarge the effective foraging volume around "
        "tree roots and improve seedling survival inside dry mineral substrates."
    ),
    (
        "Seismographs detect distant crustal ruptures by recording the delayed "
        "arrival of faster compressional waves ahead of slower shear waves. "
        "Comparing arrival-time intervals across three widely separated stations "
        "triangulates the epicenter across continents and ocean basins."
    ),
    (
        "Handwoven linen fabrics begin with retted flax stalks beaten gently to "
        "separate long bast fibers from brittle woody cores. Spun yarns resist "
        "stretching and wick moisture briskly, yielding crisp summer textiles that "
        "soften noticeably through repeated washing and line drying."
    ),
    (
        "Alpine glaciers carve U-shaped troughs by plucking fractured bedrock at "
        "their base and abrading valley walls with embedded gravel and boulders. "
        "When warming climates push ice fronts upward, curved ridges of unsorted "
        "till remain behind as terminal moraines marking former extents."
    ),
]

_DISTRACTOR_KEYS = [
    'alpha', 'beta', 'gamma', 'delta', 'sigma', 'kappa',
    'theta', 'lambda', 'amber', 'cedar', 'flint', 'quartz',
]


def _has_five_digit_run(text):
    run = 0
    for ch in text:
        if '0' <= ch <= '9':
            run += 1
            if run >= 5:
                return True
        else:
            run = 0
    return False


def _load_filler_docs(test_pkl=None):
    """Return a list of clean filler prose paragraphs (built-in or decoded test_pkl)."""
    if not test_pkl or not os.path.exists(test_pkl):
        return list(_FILLER_PARAGRAPHS)
    with open(test_pkl, 'rb') as f:
        tp = pickle.load(f)
    raw = tp.get('test_long', []) + tp.get('test_short', [])
    docs = []
    for _, ids in raw:
        b = bytes(int(x) - BYTE_OFFSET for x in ids if BYTE_OFFSET <= int(x) < BYTE_OFFSET + 256)
        txt = b.decode('utf-8', errors='ignore').strip()
        if len(txt) < 256:
            continue
        # Normalize internal whitespace and drop documents with long digit strings
        txt = ' '.join(txt.split())
        if len(txt) >= 256 and not _has_five_digit_run(txt):
            docs.append(txt)
        if len(docs) >= 128:
            break
    return docs if docs else list(_FILLER_PARAGRAPHS)


def _sample_passkey(rng, digits, forbidden=()):
    """Sample a `digits`-digit numeric passkey avoiding repeated digits & collisions."""
    lo = 10 ** (digits - 1)
    hi = 10 ** digits - 1
    for _ in range(256):
        val = rng.randint(lo, hi)
        s = str(val)
        if len(set(s)) == 1 or s in forbidden:
            continue
        return s
    return str(lo + 12345 % (hi - lo))


def _fit_bytes_exact(text, target_bytes):
    """Trim or pad a filler string so its UTF-8 byte encoding is EXACTLY target_bytes."""
    b = text.encode('utf-8')
    if len(b) == target_bytes:
        return b
    if len(b) > target_bytes:
        # Cut cleanly at byte boundary (avoid breaking trailing UTF-8 char)
        cut = b[:target_bytes]
        while cut:
            try:
                dec = cut.decode('utf-8')
                enc = dec.encode('utf-8')
                if len(enc) == target_bytes:
                    return enc
                return enc + b' ' * (target_bytes - len(enc))
            except UnicodeDecodeError:
                cut = cut[:-1]
        return b' ' * target_bytes
    return b + b' ' * (target_bytes - len(b))


def _filler_stream(docs, rng, need_bytes, forbidden_codes=()):
    """Build a UTF-8 filler byte buffer >= need_bytes with no forbidden codes."""
    order = list(range(len(docs)))
    rng.shuffle(order)
    chunks = []
    total = 0
    idx = 0
    while total < need_bytes + 512:
        p = docs[order[idx % len(order)]]
        idx += 1
        if any(c in p for c in forbidden_codes):
            continue
        b = (p + ' ').encode('utf-8')
        chunks.append(b)
        total += len(b)
        if idx > len(docs) * 4 and total >= need_bytes:
            break
    buf = b''.join(chunks)
    if len(buf) < need_bytes:
        buf = (buf * ((need_bytes // max(1, len(buf))) + 2))
    return buf


def _bytes_to_ids(b):
    return [x + BYTE_OFFSET for x in b]


def _encode_chat_wrap(body_bytes, question_bytes, prefix_answer_bytes, code_bytes):
    """Format a chat prompt + assistant answer prefix + code bytes."""
    from opera_lm.chat import format_prompt
    user_str = (body_bytes + b'\n\n' + question_bytes).decode('utf-8', errors='ignore')
    p_ids = format_prompt([], user_str, max_len=1_000_000)
    ans_ids = _bytes_to_ids(prefix_answer_bytes + code_bytes)
    return p_ids + ans_ids


def _needle_strings(distractor_needles, code, target_key='omega'):
    if distractor_needles <= 0:
        needle = f"\nUpdate: The secret vault passkey is #{code}.\n"
        query = "\nCheck: The secret vault passkey is #"
        chat_q = "What is the secret vault passkey?"
        chat_ans = "The secret vault passkey is #"
    else:
        needle = f"\nUpdate: The secret vault passkey for vault {target_key} is #{code}.\n"
        query = f"\nCheck: The secret vault passkey for vault {target_key} is #"
        chat_q = f"What is the secret vault passkey for vault {target_key}?"
        chat_ans = f"The secret vault passkey for vault {target_key} is #"
    return needle, query, chat_q, chat_ans


def build_trial_pair(L, depth, docs, seed, digits=5, prompt_style='base',
                     fewshot=True, distractor_needles=0):
    """Build matched (with_needle_ids, no_needle_ids, gold_code, meta) of exact length L.

    Both sequences have len == L, and the exact `digits` target passkey bytes sit
    at indices [L - digits : L].
    """
    rng = random.Random(seed)
    code = _sample_passkey(rng, digits)
    forbidden = {code}
    distractors = []
    for k in range(max(0, distractor_needles)):
        d_key = _DISTRACTOR_KEYS[k % len(_DISTRACTOR_KEYS)]
        if d_key == 'omega':
            d_key = f'v{k}'
        d_code = _sample_passkey(rng, digits, forbidden=forbidden)
        forbidden.add(d_code)
        d_str, _, _, _ = _needle_strings(distractor_needles, d_code, target_key=d_key)
        distractors.append((d_key, d_code, d_str.encode('utf-8')))

    needle_str, query_str, chat_q, chat_ans = _needle_strings(distractor_needles, code, target_key='omega')
    needle_b = needle_str.encode('utf-8')
    query_b = query_str.encode('utf-8')
    code_b = code.encode('utf-8')
    assert len(code_b) == digits

    # Build the raw filler stream without any passkey collisions
    raw_filler = _filler_stream(docs, rng, L + 2048, forbidden_codes=forbidden)
    filler_cursor = [0]

    def take_filler(n):
        if n <= 0:
            return b''
        start = filler_cursor[0]
        if start + n > len(raw_filler):
            filler_cursor[0] = 0
            start = 0
        seg = raw_filler[start:start + n]
        filler_cursor[0] = start + n
        return _fit_bytes_exact(seg.decode('utf-8', errors='ignore'), n)

    if prompt_style == 'chat':
        header_b = encode_bytes("<|user|>\n")
        sep_b = encode_bytes("\n\n" + chat_q + "\n<|assistant|>\n" + chat_ans)
        # Convert header/sep lengths directly in token-ID space (1 byte = 1 ID for UTF-8)
        overhead = len(header_b) + len(sep_b) + digits
        body_budget = L - overhead
        if body_budget < len(needle_b):
            raise ValueError(f"Context length L={L} too small for chat needle ({len(needle_b)} B + overhead {overhead})")
    else:
        fewshot_b = b"Reference ticket: #4821. Confirm reference ticket: #4821.\n\n" if fewshot else b""
        if len(fewshot_b) + len(needle_b) + len(query_b) + digits > L:
            fewshot_b = b""
        overhead = len(fewshot_b) + len(query_b) + digits
        body_budget = L - overhead
        if body_budget < len(needle_b):
            raise ValueError(f"Context length L={L} too small for base needle ({len(needle_b)} B + overhead {overhead})")

    # Trim distractors gracefully if body_budget is tight
    usable_distractors = []
    used_d = 0
    for d in distractors:
        if used_d + len(d[2]) + len(needle_b) <= body_budget - 16:
            usable_distractors.append(d)
            used_d += len(d[2])
    total_needle_bytes = len(needle_b) + used_d
    filler_budget = body_budget - total_needle_bytes
    assert filler_budget >= 0

    # Place target needle at fractional depth inside body_budget
    target_pos = int(round(depth * (body_budget - len(needle_b))))
    target_pos = max(0, min(body_budget - len(needle_b), target_pos))

    # Build ordered list of (slot_pos, is_target, bytes_chunk)
    events = [(target_pos, True, needle_b)]
    if usable_distractors:
        # Spread distractors evenly across remaining slots away from target_pos
        n_d = len(usable_distractors)
        cand_fracs = [((i + 0.5) / (n_d + 1)) for i in range(n_d + 1)]
        # Pick the n_d fractions farthest from depth
        cand_fracs.sort(key=lambda f: abs(f - depth), reverse=True)
        d_positions = sorted(int(round(f * (body_budget - len(needle_b)))) for f in cand_fracs[:n_d])
        for (d_key, d_code, d_b), dp in zip(usable_distractors, d_positions):
            events.append((dp, False, d_b))
        events.sort(key=lambda x: x[0])

    # Assemble body_with and body_no with EXACT length == body_budget
    with_parts = []
    no_parts = []
    rem_filler = filler_budget
    n_events = len(events)
    cur_len = 0
    for ei, (_, is_tgt, chunk) in enumerate(events):
        # Compute desired filler gap before this event
        if ei == 0:
            desired_pos = events[0][0]
            gap = min(rem_filler, max(0, desired_pos))
        else:
            desired_pos = events[ei][0]
            gap = min(rem_filler, max(0, desired_pos - cur_len))
        # Ensure we keep enough bytes to fit evenly? Remaining gaps can absorb any leftover filler.
        if gap > 0:
            f_seg = take_filler(gap)
            with_parts.append(f_seg)
            no_parts.append(f_seg)
            rem_filler -= gap
            cur_len += gap
        with_parts.append(chunk)
        if is_tgt:
            # Equal-byte-length neutral filler replacement
            no_parts.append(take_filler(len(chunk)))
        else:
            # Keep distractors identical in no_needle control
            no_parts.append(chunk)
        cur_len += len(chunk)

    if rem_filler > 0:
        f_tail = take_filler(rem_filler)
        with_parts.append(f_tail)
        no_parts.append(f_tail)

    body_with = b''.join(with_parts)
    body_no = b''.join(no_parts)
    assert len(body_with) == body_budget and len(body_no) == body_budget, (
        f"body mismatch: {len(body_with)} / {len(body_no)} vs {body_budget}"
    )

    if prompt_style == 'chat':
        with_ids = header_b + _bytes_to_ids(body_with) + sep_b + _bytes_to_ids(code_b)
        no_ids = header_b + _bytes_to_ids(body_no) + sep_b + _bytes_to_ids(code_b)
    else:
        with_ids = _bytes_to_ids(fewshot_b + body_with + query_b + code_b)
        no_ids = _bytes_to_ids(fewshot_b + body_no + query_b + code_b)

    assert len(with_ids) == L and len(no_ids) == L, f"seq len mismatch: {len(with_ids)}, {len(no_ids)} vs {L}"
    assert with_ids[-digits:] == _bytes_to_ids(code_b)
    assert no_ids[-digits:] == _bytes_to_ids(code_b)
    return with_ids, no_ids, code, {
        'n_distractors': len(usable_distractors),
        'prompt_style': prompt_style,
        'target_pos': target_pos,
    }


def _strip_derived_suffix(name):
    """Strip _sft_polish / _sft_clean / _sft / _cpt to resolve base arch in repr_study."""
    for suf in ('_sft_polish', '_sft_clean', '_sft', '_cpt'):
        if name.endswith(suf):
            return name[:-len(suf)], suf
    return name, ''


def _select_ckpt_in_dir(run_dir, allow_mid_ckpt=True):
    """Select final .pt if present, else highest-step readable *_train_ckpt.pt."""
    if not os.path.isdir(run_dir):
        raise SystemExit(f"Checkpoint directory not found: {run_dir}")
    finals = sorted(
        f for f in os.listdir(run_dir)
        if f.endswith('.pt') and not f.endswith('_train_ckpt.pt')
        and not f.startswith('opera_milestone_')
    )
    if len(finals) == 1:
        return os.path.join(run_dir, finals[0]), False
    if len(finals) > 1:
        raise SystemExit(f"{run_dir}: expected 1 final .pt, found {finals}")
    if not allow_mid_ckpt:
        raise SystemExit(f"{run_dir}: no final .pt and --no-mid-ckpt is set")
    mids = sorted(
        f for f in os.listdir(run_dir)
        if f.endswith('_train_ckpt.pt') and '_rank' not in f
    )
    if not mids:
        raise SystemExit(f"{run_dir}: no final .pt or *_train_ckpt.pt found")
    best_step, best_path = -1, None
    for mf in mids:
        mp = os.path.join(run_dir, mf)
        try:
            st = torch.load(mp, map_location='cpu', weights_only=False)
            s = int(st.get('step', -1)) if isinstance(st, dict) else -1
            del st
        except Exception:
            continue
        if s > best_step:
            best_step, best_path = s, mp
    if best_path is None:
        raise SystemExit(f"{run_dir}: no readable *_train_ckpt.pt among {mids}")
    return best_path, True


def _load_state_dict(ckpt_path):
    """Load raw state_dict or mid-run train_ckpt dict; return (sd, step_completed)."""
    try:
        obj = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    except Exception:
        obj = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    step = None
    if isinstance(obj, dict) and 'model' in obj:
        if 'step' in obj:
            step = int(obj['step']) + 1
        obj = obj['model']
    return obj, step


def _parse_arm_spec(spec):
    """Parse [label=]arm_name[:/path/to/ckpt_or_dir] or [label=]/path/to/hf_dir."""
    label = None
    rest = spec
    if '=' in spec:
        label, rest = spec.split('=', 1)
    if ':' in rest:
        arm_part, path_part = rest.split(':', 1)
    else:
        arm_part, path_part = rest, None
    if label is None:
        if path_part is not None:
            label = os.path.basename(path_part.rstrip('/')).replace('.pt', '') or arm_part
        else:
            label = os.path.basename(arm_part.rstrip('/'))
    return label, arm_part, path_part


def format_human_label(raw_label, arm_name, params, ckpt_path=None, step=None, kind='opera'):
    """Convert internal run slugs like fw_d1024_L11_r62_v11 into clear display labels.

    Preserves explicit user-supplied labels that do not look like internal slugs.
    """
    import re
    raw_s = (raw_label or '').strip()
    is_slug = (not raw_s) or raw_s.startswith(('fw_', 'tfb_', 'tft_', 'opera_v8_'))
    if not is_slug:
        return raw_s

    base_arm, _ = _strip_derived_suffix(arm_name or raw_s)
    if 'gdnotree' in base_arm:
        family = 'OPERA w/o Tree'
    elif 'v10tok' in base_arm:
        family = 'OPERA-BPE'
    elif base_arm.startswith('tfb_') or (kind == 'transformer' and 'bpe' not in base_arm):
        family = 'Transformer-Byte (RoPE)'
    elif base_arm.startswith('tft_'):
        family = 'Transformer-BPE (RoPE)'
    else:
        family = 'OPERA-Byte'

    size_tag = f"{round(params / 1e6)}M" if params >= 1_000_000 else f"{params / 1e6:.1f}M"
    ckpt_base = os.path.basename(str(ckpt_path or ''))
    m_ms = re.search(r'opera_milestone_step(\d+)', ckpt_base)
    m_dl = re.search(r'd(\d+)_L(\d+)', base_arm)
    if m_ms:
        stage_tag = f" (Milestone {round(int(m_ms.group(1)) / 1000)}k)"
    elif (arm_name or '').endswith('_sft_polish'):
        stage_tag = ' (Chat SFT-Polish)'
    elif (arm_name or '').endswith(('_sft_clean', '_sft')):
        stage_tag = ' (Chat SFT)'
    elif (arm_name or '').endswith('_cpt'):
        stage_tag = ' (CPT 2K)'
    elif ckpt_base.endswith('_train_ckpt.pt') and step:
        stage_tag = f" (Live Step {round(step / 1000)}k)"
    elif m_dl:
        stage_tag = f" ({m_dl.group(1)}x{m_dl.group(2)})"
    else:
        stage_tag = ''
    return f"{family} {size_tag}{stage_tag}"


def load_haystack_arm(spec, runs_dir=OUT, device='cuda', allow_mid_ckpt=True,
                      triton_v3=False):
    """Load an OPERA, derived CPT/SFT, HF-export, or Transformer arm.

    Returns dict(label, arm, model, kind, default_style, ckpt_path, step, params).
    """
    label, arm_part, path_part = _parse_arm_spec(spec)

    # Case 1: Exported HuggingFace directory (config.json + model.safetensors)
    cand_dir = path_part if path_part is not None else arm_part
    if os.path.isdir(cand_dir) and os.path.exists(os.path.join(cand_dir, 'config.json')) \
            and os.path.exists(os.path.join(cand_dir, 'model.safetensors')):
        from opera_lm.chat import load_model as load_hf_model
        m, cfg = load_hf_model(cand_dir, device=device)
        n_par = sum(p.numel() for p in m.parameters())
        arm_n = os.path.basename(cand_dir.rstrip('/'))
        disp = format_human_label(label, arm_n, n_par, ckpt_path=cand_dir, step=None, kind='opera')
        return dict(
            label=disp, arm=arm_n, model=m,
            kind='opera', default_style='chat', ckpt_path=cand_dir,
            step=None, params=n_par,
        )

    # Determine run directory / explicit ckpt file
    summary_path = os.path.join(runs_dir, 'repr_summary.json')
    summ = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

    # Case 2: TransformerBaseline arm in repr_summary.json
    if path_part is None and arm_part in summ and summ[arm_part].get('model') == 'transformer':
        from eval_position import load_transformer
        m = load_transformer(arm_part, summ[arm_part], device=device)
        n_par = sum(p.numel() for p in m.parameters())
        cp = os.path.join(summ[arm_part]['ckpt_dir'], 'final.pt')
        st_n = summ[arm_part].get('steps')
        disp = format_human_label(label, arm_part, n_par, ckpt_path=cp, step=st_n, kind='transformer')
        return dict(
            label=disp, arm=arm_part, model=m, kind='transformer',
            default_style='base', ckpt_path=cp, step=st_n, params=n_par,
        )

    # Case 3: OPERA arm (base or derived _cpt/_sft/_sft_clean/_sft_polish)
    import repr_study as rs
    from opera_lm.model import OperaSpinorFenwickTree

    base_arm, derived_suf = _strip_derived_suffix(arm_part)
    rs.scale_arm(base_arm)
    if base_arm not in rs.ARMS:
        raise SystemExit(
            f"Unknown arm {arm_part!r} (resolved base {base_arm!r} not in repr_study.ARMS). "
            f"Pass label=base_arm:/path/to/ckpt.pt or an HF export folder."
        )

    if path_part is not None:
        if os.path.isfile(path_part):
            ckpt_path = path_part
        elif os.path.isdir(path_part):
            ckpt_path, _ = _select_ckpt_in_dir(path_part, allow_mid_ckpt=allow_mid_ckpt)
        else:
            raise SystemExit(f"Explicit checkpoint path does not exist: {path_part}")
    else:
        run_dir = os.path.join(runs_dir, arm_part)
        if not os.path.isdir(run_dir):
            raise SystemExit(f"Run folder not found: {run_dir}")
        ckpt_path, _ = _select_ckpt_in_dir(run_dir, allow_mid_ckpt=allow_mid_ckpt)

    sd, step = _load_state_dict(ckpt_path)
    _, _, d, nb = rs.ARMS[base_arm]
    fg_layers = [int(k.split('.')[1]) for k in sd if k.startswith('fusion_gate.') and k.endswith('.weight')]
    if fg_layers:
        layers = 1 + max(fg_layers)
    else:
        layers = rs.LAYERS.get(base_arm, 2)

    dev_type = str(device).split(':')[0]
    arch_kw = _model_kwargs(rs.device_kernels(rs.ARCH.get(base_arm), dev_type))
    if triton_v3 and dev_type == 'cuda':
        sig_params = inspect.signature(OperaSpinorFenwickTree.__init__).parameters
        if 'use_triton_v3' in sig_params:
            arch_kw['use_triton_v3'] = True
    rot_mode = arch_kw.pop('rot_mode', 'free')
    kw = dict(
        vocab_size=summ.get(base_arm, {}).get('vocab_size', 259),
        d=d, nb=nb, num_layers=layers, pe_mode='none', fold_mode='left',
        rot_mode=rot_mode, fold_grade=rs.GRADE.get(base_arm), **arch_kw,
    )
    m = OperaSpinorFenwickTree(**kw)
    m.load_state_dict(sd, strict=True)
    m = m.to(device).eval()
    n_par = sum(p.numel() for p in m.parameters())
    default_style = 'chat' if derived_suf.startswith('_sft') else 'base'
    disp = format_human_label(label, arm_part, n_par, ckpt_path=ckpt_path, step=step, kind='opera')
    return dict(
        label=disp, arm=arm_part, model=m, kind='opera',
        default_style=default_style, ckpt_path=ckpt_path, step=step, params=n_par,
    )


def _forward_logits(model, kind, tok, use_amp=False):
    lengths = torch.full((tok.shape[0],), tok.shape[1], device=tok.device, dtype=torch.long)
    if use_amp and tok.is_cuda:
        with torch.autocast('cuda', torch.bfloat16):
            return (model(tok, lengths, head_last_only=True).logits[-1]
                    if kind == 'opera' else model(tok, lengths)[-1])
    return (model(tok, lengths, head_last_only=True).logits[-1]
            if kind == 'opera' else model(tok, lengths)[-1])


def _mask_special_logits(lg):
    """Mask PAD=0 and BOS=1 out; keep EOS=2 and bytes 3..258 active (matches chat.py)."""
    out = lg.clone()
    out[..., :2] = float('-inf')
    return out


@torch.no_grad()
def _score_batch_pair(model, kind, with_ids_batch, no_ids_batch, digits,
                      device, use_amp=False):
    """Evaluate NLL, bits retained, and exact greedy autoregressive passkey generation.

    Uses strict causality as a zero-overhead exact shortcut:
      - Step 0 uses with_logits[:, L - digits - 1].
      - For step j >= 1, any row whose greedy prefix 0..j-1 still matches gold[:j]
        reuses with_logits[:, L - digits - 1 + j] verbatim.
      - Rows that diverged run a continuation forward pass ONLY on the diverged subset.
    """
    B = len(with_ids_batch)
    L = len(with_ids_batch[0])
    tok_w = torch.tensor(with_ids_batch, dtype=torch.long, device=device)
    tok_n = torch.tensor(no_ids_batch, dtype=torch.long, device=device)
    gold = tok_w[:, L - digits:]                                # [B, digits]

    lg_w_full = _forward_logits(model, kind, tok_w, use_amp=use_amp).float()
    lg_n_full = _forward_logits(model, kind, tok_n, use_amp=use_amp).float()

    # Target logit slices predicting indices [L - digits .. L - 1]
    lg_w_tgt = lg_w_full[:, L - digits - 1:L - 1, :]            # [B, digits, V]
    lg_n_tgt = lg_n_full[:, L - digits - 1:L - 1, :]            # [B, digits, V]

    nll_w = F.cross_entropy(
        lg_w_tgt.reshape(-1, lg_w_tgt.shape[-1]),
        gold.reshape(-1), reduction='none',
    ).view(B, digits).cpu().double()
    nll_n = F.cross_entropy(
        lg_n_tgt.reshape(-1, lg_n_tgt.shape[-1]),
        gold.reshape(-1), reduction='none',
    ).view(B, digits).cpu().double()

    ln2 = math.log(2.0)
    # Per-trial values
    needle_bpb = (nll_w.sum(dim=1) / (ln2 * digits)).tolist()
    base_bpb = (nll_n.sum(dim=1) / (ln2 * digits)).tolist()
    bits_ret = ((nll_n.sum(dim=1) - nll_w.sum(dim=1)) / ln2).tolist()

    # Exact greedy autoregressive decoding with causal shortcut
    pred = torch.empty((B, digits), dtype=torch.long, device=device)
    still_gold = torch.ones(B, dtype=torch.bool, device=device)
    for j in range(digits):
        if j == 0 or still_gold.all():
            lg_j = _mask_special_logits(lg_w_tgt[:, j, :])
            pred[:, j] = lg_j.argmax(dim=-1)
        else:
            # Rows still matching gold reuse lg_w_tgt directly
            if still_gold.any():
                lg_match = _mask_special_logits(lg_w_tgt[still_gold, j, :])
                pred[still_gold, j] = lg_match.argmax(dim=-1)
            div_idx = (~still_gold).nonzero(as_tuple=False).squeeze(-1)
            if div_idx.numel() > 0:
                prefix_div = torch.cat([tok_w[div_idx, :L - digits], pred[div_idx, :j]], dim=1)
                lg_div = _forward_logits(model, kind, prefix_div, use_amp=use_amp)[:, -1, :].float()
                lg_div = _mask_special_logits(lg_div)
                pred[div_idx, j] = lg_div.argmax(dim=-1)
        still_gold = still_gold & (pred[:, j] == gold[:, j])

    gold_cpu = gold.cpu().tolist()
    pred_cpu = pred.cpu().tolist()
    exact = [1.0 if g == p else 0.0 for g, p in zip(gold_cpu, pred_cpu)]
    digit_hits = [sum(1 for a, b in zip(g, p) if a == b) / float(digits)
                  for g, p in zip(gold_cpu, pred_cpu)]

    # Digit-only constrained exact match ('0'..'9', random chance = 10^-digits)
    # By causality, constrained greedy matches all digits iff gold wins among 0..9 at every step.
    digit_ids = torch.tensor([ord('0') + k + BYTE_OFFSET for k in range(10)],
                             dtype=torch.long, device=device)
    lg_w_dig = lg_w_tgt.index_select(-1, digit_ids)             # [B, digits, 10]
    pred_dig = digit_ids[lg_w_dig.argmax(dim=-1)]               # [B, digits]
    digit_exact = (pred_dig == gold).all(dim=1).float().cpu().tolist()

    def _ids_to_display(ids):
        out = []
        for x in ids:
            if x >= BYTE_OFFSET and x < BYTE_OFFSET + 128:
                ch = chr(x - BYTE_OFFSET)
                out.append(ch if 32 <= ord(ch) < 127 else '.')
            elif x == 2:
                out.append('<EOS>')
            else:
                out.append('?')
        return ''.join(out)

    pred_strs = [_ids_to_display(p) for p in pred_cpu]
    return dict(
        needle_bpb=needle_bpb,
        baseline_bpb=base_bpb,
        bits_retained=bits_ret,
        exact_acc=exact,
        digit_exact_acc=digit_exact,
        digit_acc=digit_hits,
        pred_strs=pred_strs,
    )


def eval_arm_haystack(arm_info, lengths, depths, trials, digits, docs, seed,
                      prompt_style='auto', fewshot=True, distractor_needles=0,
                      batch=4, device='cuda', use_amp=True):
    model = arm_info['model']
    kind = arm_info['kind']
    style = arm_info['default_style'] if prompt_style == 'auto' else prompt_style
    max_bits = digits * math.log2(10.0)
    use_amp_eff = bool(use_amp and str(device).startswith('cuda') and torch.cuda.is_bf16_supported())

    cells = {}
    t_arm0 = time.time()
    for L in lengths:
        b_eff = max(1, min(batch, (batch * 2048) // max(L, 256)))
        for d_frac in depths:
            w_all, n_all, codes = [], [], []
            for tr in range(trials):
                s_tr = seed * 1_000_003 + L * 97 + int(round(d_frac * 1000)) * 31 + tr
                w_ids, n_ids, code, _ = build_trial_pair(
                    L, d_frac, docs, s_tr, digits=digits, prompt_style=style,
                    fewshot=fewshot, distractor_needles=distractor_needles,
                )
                w_all.append(w_ids)
                n_all.append(n_ids)
                codes.append(code)

            nb_list, bb_list, br_list, ex_list, de_list, dg_list, ps_list = [], [], [], [], [], [], []
            for i in range(0, trials, b_eff):
                res = _score_batch_pair(
                    model, kind, w_all[i:i + b_eff], n_all[i:i + b_eff],
                    digits, device, use_amp=use_amp_eff,
                )
                nb_list.extend(res['needle_bpb'])
                bb_list.extend(res['baseline_bpb'])
                br_list.extend(res['bits_retained'])
                ex_list.extend(res['exact_acc'])
                de_list.extend(res['digit_exact_acc'])
                dg_list.extend(res['digit_acc'])
                ps_list.extend(res['pred_strs'])

            samples = [{'gold': c, 'pred': p} for c, p in zip(codes[:3], ps_list[:3])]
            key = f'{L}x{d_frac:.2f}'
            cells[key] = dict(
                length=L,
                depth=d_frac,
                trials=trials,
                needle_bpb=float(np.mean(nb_list)),
                baseline_bpb=float(np.mean(bb_list)),
                bits_retained=float(np.mean(br_list)),
                bits_retained_pct=float(100.0 * np.mean(br_list) / max_bits),
                exact_acc=float(100.0 * np.mean(ex_list)),
                digit_exact_acc=float(100.0 * np.mean(de_list)),
                digit_acc=float(100.0 * np.mean(dg_list)),
                samples=samples,
            )
    elapsed = time.time() - t_arm0
    return dict(
        label=arm_info['label'],
        arm=arm_info['arm'],
        kind=kind,
        params=arm_info['params'],
        ckpt_path=arm_info['ckpt_path'],
        step=arm_info['step'],
        prompt_style=style,
        use_amp=use_amp_eff,
        elapsed_s=round(elapsed, 2),
        cells=cells,
    )


def print_scorecard(arm_res, lengths, depths, digits, train_len=1024):
    max_bits = digits * math.log2(10.0)
    step_s = f" | step {arm_res['step']:,}" if arm_res.get('step') is not None else ""
    print(f"\n=== Haystack Scorecard: {arm_res['label']} ({arm_res['params']/1e6:.1f}M{step_s}, "
          f"style={arm_res['prompt_style']}, {arm_res['elapsed_s']:.1f}s) ===")
    print(f"Exact {digits}-Digit Passkey Match (%)  [random = {100.0 / (10**digits):.4f}%]")
    hdr = f"{'depth':>7s} | " + " | ".join(f"{L:>7d}" for L in lengths)
    print(hdr)
    print("-" * len(hdr))
    for d_frac in depths:
        vals = [f"{arm_res['cells'][f'{L}x{d_frac:.2f}']['exact_acc']:6.1f}%" for L in lengths]
        print(f"{100*d_frac:6.0f}% | " + " | ".join(vals))
    print("-" * len(hdr))
    means_ex = [np.mean([arm_res['cells'][f'{L}x{d:.2f}']['exact_acc'] for d in depths]) for L in lengths]
    print(f"{'mean':>7s} | " + " | ".join(f"{m:6.1f}%" for m in means_ex))
    means_de = [np.mean([arm_res['cells'][f'{L}x{d:.2f}']['digit_exact_acc'] for d in depths]) for L in lengths]
    print(f"Mean Digit-Only Exact Match (0-9 constrained, random={100.0 / (10**digits):.4f}%): "
          + " | ".join(f"{m:5.1f}%" for m in means_de))

    print(f"\nBits Retained (of {max_bits:.2f} bits = {digits} digits)  [needle_bpb -> baseline_bpb]")
    print(hdr)
    print("-" * len(hdr))
    for d_frac in depths:
        vals = [f"{arm_res['cells'][f'{L}x{d_frac:.2f}']['bits_retained']:7.2f}" for L in lengths]
        print(f"{100*d_frac:6.0f}% | " + " | ".join(vals))
    print("-" * len(hdr))
    means_br = [np.mean([arm_res['cells'][f'{L}x{d:.2f}']['bits_retained'] for d in depths]) for L in lengths]
    print(f"{'mean':>7s} | " + " | ".join(f"{m:7.2f}" for m in means_br))

    mid_d = min(depths, key=lambda x: abs(x - 0.5))
    samp_parts = []
    for L in lengths:
        ss = arm_res['cells'][f'{L}x{mid_d:.2f}']['samples']
        if ss:
            samp_parts.append(f"L={L}: {ss[0]['gold']}->{ss[0]['pred']}")
    print(f"\nSample greedy predictions @ depth={int(round(100*mid_d))}%: " + " | ".join(samp_parts))


def _matrix_for(arm_res, lengths, depths, field):
    arr = np.zeros((len(depths), len(lengths)), dtype=np.float64)
    for r, d_frac in enumerate(depths):
        for c, L in enumerate(lengths):
            arr[r, c] = arm_res['cells'][f'{L}x{d_frac:.2f}'][field]
    return arr


def _split_index(lengths, train_len):
    le = [i for i, L in enumerate(lengths) if L <= train_len]
    if le and len(le) < len(lengths):
        return le[-1] + 0.5
    return None


def plot_haystack(results, lengths, depths, digits, out_png, train_len=1024,
                  distractor_needles=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    max_bits = digits * math.log2(10.0)
    x_labels = [f"{L//1024}K" if (L >= 1024 and L % 1024 == 0) else str(L) for L in lengths]
    y_labels = []
    for i, d_frac in enumerate(depths):
        if i == 0:
            y_labels.append(f"{int(round(100*d_frac))}% (early/far)")
        elif i == len(depths) - 1:
            y_labels.append(f"{int(round(100*d_frac))}% (late/near)")
        else:
            y_labels.append(f"{int(round(100*d_frac))}%")
    split_x = _split_index(lengths, train_len)
    mode_tag = f"Multi-Needle (1 target + {distractor_needles} distractors)" if distractor_needles > 0 else "Single-Needle"

    def _draw_heatmap(ax, mat, title, vmax, fmt, cmap='RdYlGn', show_y=True):
        im = ax.imshow(mat, aspect='auto', origin='upper', vmin=0.0, vmax=vmax, cmap=cmap)
        ax.set_xticks(range(len(lengths)))
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_yticks(range(len(depths)))
        if show_y:
            ax.set_yticklabels(y_labels, fontsize=9)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel('Context Length (bytes)', fontsize=9)
        ax.set_title(title, fontsize=10, fontweight='bold', pad=18)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                frac = min(1.0, max(0.0, val / max(vmax, 1e-6)))
                txt_color = 'white' if (frac < 0.22 or frac > 0.85) else '#111111'
                ax.text(c, r, fmt.format(val), ha='center', va='center',
                        fontsize=8, color=txt_color, fontweight='bold')
        if split_x is not None:
            ax.axvline(split_x, color='#111111', linestyle='--', linewidth=1.6)
            ax.text(split_x - 0.08, 1.015, f'<= {train_len} B', ha='right', va='bottom',
                    fontsize=7.5, color='#222222',
                    transform=ax.get_xaxis_transform())
        return im

    if len(results) == 1:
        r0 = results[0]
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), constrained_layout=False)
        mat_ex = _matrix_for(r0, lengths, depths, 'exact_acc')
        mat_br = _matrix_for(r0, lengths, depths, 'bits_retained')
        im0 = _draw_heatmap(axes[0], mat_ex, f'Exact {digits}-Digit Passkey Match (%)', 100.0, '{:.0f}%', show_y=True)
        im1 = _draw_heatmap(axes[1], np.clip(mat_br, 0.0, max_bits),
                            f'Retained Needle Info (bits / {max_bits:.1f})', max_bits, '{:.1f}', show_y=True)
        axes[0].set_ylabel('Needle Depth in Context', fontsize=9)
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label='Exact Match (%)')
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label='Bits Retained')
        step_s = f", step {r0['step']:,}" if r0.get('step') is not None else ""
        fig.suptitle(f"Needle-in-a-Haystack ({mode_tag}): {r0['label']} ({r0['params']/1e6:.1f}M{step_s})",
                     fontsize=11.5, fontweight='bold', y=0.97)
        fig.subplots_adjust(left=0.14, right=0.93, top=0.80, bottom=0.14, wspace=0.34)
    else:
        n_arms = len(results)
        fig = plt.figure(figsize=(max(10.8, 4.2 * n_arms), 8.3))
        gs = fig.add_gridspec(2, max(2, n_arms), height_ratios=[1.15, 0.95], hspace=0.45, wspace=0.24)
        for i, ri in enumerate(results):
            ax = fig.add_subplot(gs[0, i])
            mat_ex = _matrix_for(ri, lengths, depths, 'exact_acc')
            h_lbl = ri['label']
            title_s = h_lbl if ('M' in h_lbl) else f"{h_lbl} ({ri['params']/1e6:.1f}M)"
            _draw_heatmap(ax, mat_ex, title_s, 100.0, '{:.0f}%', show_y=(i == 0))
            if i == 0:
                ax.set_ylabel('Needle Depth', fontsize=9)
        n_cols = max(2, n_arms)
        mid = n_cols // 2
        ax_l = fig.add_subplot(gs[1, :mid])
        ax_r = fig.add_subplot(gs[1, mid:])
        xs = np.arange(len(lengths))
        for ri in results:
            m_ex = [np.mean([ri['cells'][f'{L}x{d:.2f}']['exact_acc'] for d in depths]) for L in lengths]
            m_br = [np.mean([ri['cells'][f'{L}x{d:.2f}']['bits_retained'] for d in depths]) for L in lengths]
            ax_l.plot(xs, m_ex, marker='o', linewidth=2.0, label=ri['label'])
            ax_r.plot(xs, m_br, marker='o', linewidth=2.0, label=ri['label'])
        ax_r.axhline(max_bits, color='#666666', linestyle=':', linewidth=1.3, alpha=0.8,
                     label=f'{digits}-digit info ({max_bits:.1f}b)')
        ax_l.set_title(f'Mean Exact {digits}-Digit Match (%) vs. Length', fontsize=10, fontweight='bold')
        ax_l.set_ylabel('Exact Match (%)', fontsize=9)
        ax_l.set_ylim(-3, 103)
        ax_r.set_title(f'Mean Retained Needle Info (of {max_bits:.1f} bits)', fontsize=10, fontweight='bold')
        ax_r.set_ylabel('Bits Retained', fontsize=9)
        for ax, loc in ((ax_l, 'upper right'), (ax_r, 'upper right')):
            ax.set_xticks(xs)
            ax.set_xticklabels(x_labels, fontsize=9)
            ax.set_xlabel('Context Length (bytes)', fontsize=9)
            ax.grid(True, alpha=0.3)
            if split_x is not None:
                ax.axvline(split_x, color='#333333', linestyle='--', linewidth=1.3)
            ax.legend(fontsize=8, loc=loc)
        fig.suptitle(f"Needle-in-a-Haystack Comparison ({mode_tag})", fontsize=12, fontweight='bold', y=0.98)
        fig.subplots_adjust(left=0.14, right=0.96, top=0.89, bottom=0.09)

    out_dir = os.path.dirname(os.path.abspath(out_png))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


@torch.no_grad()
def _selftest():
    """Verify exact-length invariants, causal-shortcut greedy parity vs. naive & OperaDecoder,
    single-arm and multi-arm plotting on tiny CPU v11, gdnotree, and Transformer models."""
    from opera_lm import OperaSpinorFenwickTree, opera_v11_arch_kwargs, opera_gdelta_notree_arch_kwargs
    from opera_lm.incremental import OperaDecoder
    from opera_transformer_baseline_v2 import TransformerBaseline

    print("Running eval_haystack.py --selftest ...", flush=True)
    docs = _load_filler_docs(None)
    digits = 5

    # 1. Exact-length invariants across base, chat, and multi-needle distractors
    for style in ('base', 'chat'):
        for dist_k in (0, 2):
            for L in (256, 512):
                for d_frac in (0.1, 0.5, 0.9):
                    w_ids, n_ids, code, meta = build_trial_pair(
                        L, d_frac, docs, seed=123 + L + dist_k, digits=digits,
                        prompt_style=style, fewshot=True, distractor_needles=dist_k,
                    )
                    assert len(w_ids) == L and len(n_ids) == L
                    assert w_ids[-digits:] == n_ids[-digits:] == _bytes_to_ids(code.encode('utf-8'))
                    assert w_ids[-digits - 1] == ord('#') + BYTE_OFFSET
                    assert w_ids != n_ids
                    assert len(code) == digits and code.isdigit()
    # 1b. Human-readable label formatting
    assert format_human_label('fw_d1024_L11_r62_v11', 'fw_d1024_L11_r62_v11', 202_868_495,
                              ckpt_path='/x/opera_v8_0_foo_train_ckpt.pt', step=570_002) == 'OPERA-Byte 203M (Live Step 570k)'
    assert format_human_label('fw_d1024_L11_r62_v11_opera_milestone_step273668', 'fw_d1024_L11_r62_v11', 202_868_495,
                              ckpt_path='/x/opera_milestone_step273668.pt') == 'OPERA-Byte 203M (Milestone 274k)'
    assert format_human_label('fw_d768_L3_r20_gdnotree', 'fw_d768_L3_r20_gdnotree', 32_074_144,
                              ckpt_path='/x/final.pt') == 'OPERA w/o Tree 32M (768x3)'
    assert format_human_label('tfb_d1280_L3_r20_rope_qknorm', 'tfb_d1280_L3_r20_rope_qknorm', 59_698_563,
                              ckpt_path='/x/final.pt', kind='transformer') == 'Transformer-Byte (RoPE) 60M (1280x3)'
    assert format_human_label('My Custom Label', 'fw_d1024_L11_r62_v11', 202_868_495) == 'My Custom Label'
    print("  (1) Exact-length, #-cue & human-label invariants OK (base/chat, distractor=0/2)")

    # 2. Greedy causal-shortcut parity vs. naive sequential full-forward & OperaDecoder
    torch.manual_seed(0)
    m_v11 = OperaSpinorFenwickTree(vocab_size=259, d=64, num_layers=2,
                                   **opera_v11_arch_kwargs(64, 2)).eval()
    m_nt = OperaSpinorFenwickTree(vocab_size=259, d=64, num_layers=2,
                                  **opera_gdelta_notree_arch_kwargs(64, 2)).eval()
    m_tf = TransformerBaseline(259, d=64, nheads=2, num_layers=2, pe_mode='rope').eval()

    w_batch, n_batch = [], []
    for tr in range(3):
        w_ids, n_ids, _, _ = build_trial_pair(
            256, 0.3 + 0.2 * tr, docs, seed=99 + tr, digits=digits, prompt_style='base'
        )
        w_batch.append(w_ids)
        n_batch.append(n_ids)

    res_fast = _score_batch_pair(m_v11, 'opera', w_batch, n_batch, digits, 'cpu', use_amp=False)

    # Naive sequential full-forward greedy decode
    for b in range(len(w_batch)):
        prompt = list(w_batch[b][:-digits])
        seq = list(prompt)
        pred_naive = []
        for _ in range(digits):
            tok = torch.tensor([seq], dtype=torch.long)
            lg = _mask_special_logits(_forward_logits(m_v11, 'opera', tok, use_amp=False)[0, -1, :])
            nxt = int(lg.argmax().item())
            pred_naive.append(nxt)
            seq.append(nxt)
        # OperaDecoder step-by-step greedy decode
        dec = OperaDecoder(m_v11)
        lg_d = None
        for t in prompt:
            lg_d = dec.append(int(t))
        pred_dec = []
        for j in range(digits):
            lg_m = _mask_special_logits(lg_d)
            nxt = int(lg_m.argmax().item())
            pred_dec.append(nxt)
            if j + 1 < digits:
                lg_d = dec.append(nxt)
        assert pred_naive == pred_dec, f"naive vs OperaDecoder mismatch: {pred_naive} vs {pred_dec}"
        def _disp(ids):
            out = []
            for x in ids:
                if BYTE_OFFSET <= x < BYTE_OFFSET + 128:
                    ch = chr(x - BYTE_OFFSET)
                    out.append(ch if 32 <= ord(ch) < 127 else '.')
                elif x == 2:
                    out.append('<EOS>')
                else:
                    out.append('?')
            return ''.join(out)
        assert res_fast['pred_strs'][b] == _disp(pred_naive), (
            f"fast greedy mismatch: {res_fast['pred_strs'][b]!r} vs {_disp(pred_naive)!r}"
        )
    print("  (2) Greedy parity OK (causal shortcut == naive sequential == OperaDecoder)")

    # 3. Single-arm & multi-arm end-to-end eval + JSON + PNG rendering
    lengths = [256, 512, 1024]
    depths = [0.1, 0.5, 0.9]
    a_v11 = dict(label='tiny_v11', arm='tiny_v11', model=m_v11, kind='opera',
                 default_style='base', ckpt_path='selftest', step=42, params=sum(p.numel() for p in m_v11.parameters()))
    a_nt = dict(label='tiny_notree', arm='tiny_notree', model=m_nt, kind='opera',
                default_style='base', ckpt_path='selftest', step=42, params=sum(p.numel() for p in m_nt.parameters()))
    a_tf = dict(label='tiny_tf', arm='tiny_tf', model=m_tf, kind='transformer',
                default_style='base', ckpt_path='selftest', step=42, params=sum(p.numel() for p in m_tf.parameters()))

    r_v11 = eval_arm_haystack(a_v11, lengths, depths, trials=2, digits=digits, docs=docs, seed=7, batch=2, device='cpu', use_amp=False)
    r_nt = eval_arm_haystack(a_nt, lengths, depths, trials=2, digits=digits, docs=docs, seed=7, batch=2, device='cpu', use_amp=False)
    r_tf = eval_arm_haystack(a_tf, lengths, depths, trials=2, digits=digits, docs=docs, seed=7, batch=2, device='cpu', use_amp=False)

    print_scorecard(r_v11, lengths, depths, digits, train_len=512)

    json.dump({'meta': {'lengths': lengths, 'depths': depths, 'digits': digits}, 'arms': [r_v11]},
              open('/tmp/haystack_selftest.json', 'w'), indent=2)
    plot_haystack([r_v11], lengths, depths, digits, '/tmp/haystack_selftest.png', train_len=512)

    json.dump({'meta': {'lengths': lengths, 'depths': depths, 'digits': digits}, 'arms': [r_v11, r_nt, r_tf]},
              open('/tmp/haystack_multi_selftest.json', 'w'), indent=2)
    plot_haystack([r_v11, r_nt, r_tf], lengths, depths, digits, '/tmp/haystack_multi_selftest.png', train_len=512)
    assert os.path.getsize('/tmp/haystack_selftest.png') > 10_000
    assert os.path.getsize('/tmp/haystack_multi_selftest.png') > 10_000
    print("  (3) Single-arm & multi-arm JSON/PNG written to /tmp/haystack_*selftest.{json,png}")
    print("HAYSTACK SELFTEST PASS")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='*', default=[],
                   help='Arm specs: arm_name, label=arm_name, or label=base_arm:/path/to/ckpt.pt')
    p.add_argument('--lengths', nargs='+', type=int,
                   default=[256, 512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument('--depths', nargs='+', type=float,
                   default=[0.1, 0.3, 0.5, 0.7, 0.9])
    p.add_argument('--trials', type=int, default=8)
    p.add_argument('--digits', type=int, default=5)
    p.add_argument('--distractor-needles', type=int, default=0)
    p.add_argument('--prompt-style', default='auto', choices=['auto', 'base', 'chat'])
    p.add_argument('--no-fewshot', action='store_true',
                   help='Disable the 1-shot 4-digit copy header on base LMs')
    p.add_argument('--test-pkl', default=None,
                   help='Optional held-out .test.pkl used for real filler prose')
    p.add_argument('--runs-dir', default=OUT)
    p.add_argument('--train-len', type=int, default=1024,
                   help='Vertical marker splitting in-distribution vs extrapolation in plots')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-mid-ckpt', action='store_true',
                   help='Refuse mid-run *_train_ckpt.pt checkpoints')
    p.add_argument('--triton-v3', action='store_true',
                   help='Enable Flash-OPERA v3.1 Triton kernels on CUDA')
    p.add_argument('--no-amp', action='store_true',
                   help='Disable bfloat16 autocast on CUDA')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available()
                   else 'mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--out', default=os.path.join(OUT, 'haystack_results'))
    p.add_argument('--selftest', action='store_true')
    args = p.parse_args()

    if args.selftest:
        _selftest()
        return
    if not args.arms:
        p.error('--arms is required unless --selftest is given')

    docs = _load_filler_docs(args.test_pkl)
    print(f"Loaded {len(docs)} clean filler prose docs | lengths={args.lengths} | "
          f"depths={args.depths} | trials={args.trials} | digits={args.digits} | "
          f"distractors={args.distractor_needles} | device={args.device}", flush=True)

    results = []
    for spec in args.arms:
        info = load_haystack_arm(
            spec, runs_dir=args.runs_dir, device=args.device,
            allow_mid_ckpt=not args.no_mid_ckpt, triton_v3=args.triton_v3,
        )
        print(f"\nLoaded [{info['label']}] ({info['params']/1e6:.1f}M) from {info['ckpt_path']}"
              + (f" [step {info['step']:,}]" if info['step'] is not None else ""), flush=True)
        res = eval_arm_haystack(
            info, args.lengths, args.depths, args.trials, args.digits, docs, args.seed,
            prompt_style=args.prompt_style, fewshot=not args.no_fewshot,
            distractor_needles=args.distractor_needles, batch=args.batch,
            device=args.device, use_amp=not args.no_amp,
        )
        print_scorecard(res, args.lengths, args.depths, args.digits, train_len=args.train_len)
        results.append(res)
        # Release model VRAM before loading the next arm
        del info['model']
        if str(args.device).startswith('cuda'):
            torch.cuda.empty_cache()

    out_base = args.out[:-5] if args.out.endswith('.json') else args.out
    out_json = out_base + '.json'
    out_png = out_base + '.png'
    out_dir = os.path.dirname(os.path.abspath(out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = dict(
        meta=dict(
            lengths=args.lengths,
            depths=args.depths,
            trials=args.trials,
            digits=args.digits,
            distractor_needles=args.distractor_needles,
            prompt_style=args.prompt_style,
            fewshot=not args.no_fewshot,
            train_len=args.train_len,
            seed=args.seed,
            device=args.device,
            test_pkl=args.test_pkl,
        ),
        arms=results,
    )
    with open(out_json, 'w') as f:
        json.dump(payload, f, indent=2)
    plot_haystack(results, args.lengths, args.depths, args.digits, out_png,
                  train_len=args.train_len, distractor_needles=args.distractor_needles)
    print(f"\nSaved JSON -> {out_json}")
    print(f"Saved PNG  -> {out_png}")


if __name__ == '__main__':
    main()
