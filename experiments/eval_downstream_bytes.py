"""Zero-shot downstream multiple-choice evaluation (byte-length-normalized BPB)
for OPERA byte/BPE arms and matched Transformer/Mamba baselines.

Scores exact conditional cross-entropy of every candidate continuation suffix
given its prompt prefix:
  - Raw accuracy (acc_raw): argmax_c log P(choice_c | prompt)
  - Byte-normalized accuracy (acc_bpb): argmin_c NLL(choice_c | prompt) / bytes(choice_c)

Using utf-8 byte length as the normalization denominator makes byte models
and BPE token models 100% comparable on the exact same scale.

Tasks supported: hellaswag, arc_easy, arc_challenge, piqa, winogrande.

  python experiments/eval_downstream_bytes.py \\
      --arms fw_d1024_L3_r20_v11 tfb_d1280_L3_r20_rope_qknorm tft_d768_L3_r20_qknorm \\
      --tasks hellaswag arc_easy arc_challenge winogrande --limit 1000 --device cuda
"""
import argparse
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'opera-chat'))

from arm_utils import OUT                                        # noqa: E402
from eval_position import load_model                             # noqa: E402
from opera_lm.reprs import encode_bytes                          # noqa: E402


def _clean_hs(text):
    text = text.strip().replace(' [title]', '. ')
    text = re.sub(r'\[.*?\]', '', text)
    text = text.replace('  ', ' ')
    return text


def _load_task_items(task, limit=1000):
    """Return list of dicts {'ctx': str, 'choices': list[str], 'gold': int}."""
    from datasets import load_dataset
    items = []
    if task == 'hellaswag':
        ds = load_dataset('Rowan/hellaswag', split='validation')
        for row in ds:
            ctx = _clean_hs(row['activity_label'] + ': ' + row['ctx'])
            choices = [' ' + _clean_hs(e) for e in row['endings']]
            items.append({'ctx': ctx, 'choices': choices, 'gold': int(row['label'])})
            if limit and len(items) >= limit:
                break
    elif task in ('arc_easy', 'arc_challenge'):
        cfg = 'ARC-Easy' if task == 'arc_easy' else 'ARC-Challenge'
        ds = load_dataset('allenai/ai2_arc', cfg, split='test')
        for row in ds:
            labels = row['choices']['label']
            texts = row['choices']['text']
            key = row['answerKey']
            if key not in labels:
                continue
            items.append({
                'ctx': f"Question: {row['question']}\nAnswer:",
                'choices': [' ' + t.strip() for t in texts],
                'gold': labels.index(key),
            })
            if limit and len(items) >= limit:
                break
    elif task == 'piqa':
        ds = load_dataset('ybisk/piqa', split='validation', trust_remote_code=True)
        for row in ds:
            items.append({
                'ctx': f"Question: {row['goal']}\nAnswer:",
                'choices': [' ' + row['sol1'].strip(), ' ' + row['sol2'].strip()],
                'gold': int(row['label']),
            })
            if limit and len(items) >= limit:
                break
    elif task == 'winogrande':
        ds = load_dataset('allenai/winogrande', 'winogrande_xl', split='validation')
        for row in ds:
            sent = row['sentence']
            opt1, opt2 = row['option1'], row['option2']
            prefix, _, suffix = sent.partition('_')
            # Score the full clause following the blank conditioned on prefix
            choices = [opt1 + suffix, opt2 + suffix]
            items.append({'ctx': prefix, 'choices': choices, 'gold': int(row['answer']) - 1})
            if limit and len(items) >= limit:
                break
    else:
        raise ValueError(f'Unknown task {task!r}')
    return items


def encode_pair(ctx, choice, vocab_size, tokenizer=None, max_len=1024):
    """Return (full_ids, cont_start_idx, byte_len) clipped to fit max_len."""
    byte_len = max(1, len(choice.encode('utf-8')))
    if vocab_size == 259 or tokenizer is None:
        c_ids = encode_bytes(ctx)
        f_ids = encode_bytes(ctx + choice)
        start = len(c_ids)
    else:
        c_ids = tokenizer.encode(ctx).ids
        f_ids = tokenizer.encode(ctx + choice).ids
        # Longest common prefix so boundary BPE merges still score cleanly
        lcp = 0
        for a, b in zip(c_ids, f_ids):
            if a != b:
                break
            lcp += 1
        start = max(1, lcp) if lcp < len(f_ids) else max(1, len(f_ids) - 1)
    if len(f_ids) > max_len:
        trim = len(f_ids) - max_len
        f_ids = f_ids[trim:]
        start = max(1, start - trim)
    return f_ids, start, byte_len


@torch.no_grad()
def score_candidates(model, kind, encoded_batch, pad_id=0, device='cuda'):
    """encoded_batch: list[(full_ids, start, byte_len)]. Returns list[(nll_nats, bpb)]."""
    if not encoded_batch:
        return []
    B = len(encoded_batch)
    L = max(len(x[0]) for x in encoded_batch)
    tok = torch.full((B, L), pad_id, dtype=torch.long, device=device)
    lens = torch.zeros(B, dtype=torch.long, device=device)
    for b, (ids, _, _) in enumerate(encoded_batch):
        n = len(ids)
        tok[b, :n] = torch.tensor(ids, dtype=torch.long, device=device)
        lens[b] = n
    logits = (model(tok, lens, head_last_only=True).logits[-1]
              if kind == 'opera' else model(tok, lens)[-1])
    lp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tgt = tok[:, 1:]
    tok_nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()
    out = []
    ln2 = math.log(2.0)
    for b, (ids, start, blen) in enumerate(encoded_batch):
        n = len(ids)
        # targets[t] predicts ids[t+1]; indices [start-1 .. n-2] correspond to ids[start .. n-1]
        s0 = max(0, start - 1)
        s1 = max(s0 + 1, n - 1)
        nll = float(tok_nll[b, s0:s1].sum().item())
        out.append((nll, (nll / ln2) / blen))
    return out


def eval_arm_on_task(model, kind, vocab_size, items, tokenizer, max_len, batch, device):
    flat_inputs = []
    spans = []
    for it in items:
        s0 = len(flat_inputs)
        for ch in it['choices']:
            flat_inputs.append(encode_pair(it['ctx'], ch, vocab_size, tokenizer, max_len=max_len))
        spans.append((s0, len(flat_inputs), it['gold']))
    scores = []
    for i in range(0, len(flat_inputs), batch):
        scores.extend(score_candidates(model, kind, flat_inputs[i:i + batch], device=device))
    raw_ok = bpb_ok = 0
    for s0, s1, gold in spans:
        sub = scores[s0:s1]
        pred_raw = min(range(len(sub)), key=lambda k: sub[k][0])
        pred_bpb = min(range(len(sub)), key=lambda k: sub[k][1])
        raw_ok += int(pred_raw == gold)
        bpb_ok += int(pred_bpb == gold)
    n = max(1, len(spans))
    return dict(n=len(spans), acc_raw=raw_ok / n, acc_bpb=bpb_ok / n)


def load_any_arm(name, summ, device):
    """Wrap eval_position.load_model without rejecting tokenized arms (BPE)."""
    row = summ.get(name, {})
    if row.get('model') == 'transformer':
        from opera_transformer_baseline_v2 import TransformerBaseline
        m = TransformerBaseline(
            row['vocab_size'], d=row['d'], nheads=row['nb'],
            num_layers=row['layers'], pe_mode=row['pe'],
            max_pe_len=max(2048, row['max_len'] * 2),
            qk_norm=row.get('qk_norm', False),
            attn_logit_cap=row.get('attn_logit_cap', 0.0))
        sd = torch.load(os.path.join(row['ckpt_dir'], 'final.pt'),
                        map_location='cpu', weights_only=True)
        m.load_state_dict(sd, strict=True)
        return m.to(device).eval(), 'transformer', row['vocab_size'], row['max_len']
    m, kind = load_model(name, summ, device)
    return m, kind, int(getattr(m, 'vocab_size', row.get('vocab_size', 259))), int(row.get('max_len', 1024))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--tasks', nargs='+',
                   default=['hellaswag', 'arc_easy', 'arc_challenge', 'winogrande'])
    p.add_argument('--limit', type=int, default=1000,
                   help='max examples per task (0 = full split)')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available()
                   else 'mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--summary', default=os.path.join(OUT, 'repr_summary.json'))
    p.add_argument('--tokenizer-path', default=os.path.join(ROOT, 'opera-chat', 'tokenizer.json'))
    p.add_argument('--out', default=os.path.join(OUT, 'downstream_bytes.json'))
    args = p.parse_args()

    summ = json.load(open(args.summary)) if os.path.exists(args.summary) else {}
    task_data = {}
    for t in args.tasks:
        t0 = time.time()
        try:
            task_data[t] = _load_task_items(t, limit=args.limit)
            print(f"Loaded {t}: {len(task_data[t])} items ({time.time() - t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"WARNING: failed to load {t} ({e}); skipping", flush=True)

    tok_bpe = None
    results = {}
    for arm in args.arms:
        model, kind, vsz, max_len = load_any_arm(arm, summ, args.device)
        if vsz > 259 and tok_bpe is None and os.path.exists(args.tokenizer_path):
            from tokenizers import Tokenizer
            tok_bpe = Tokenizer.from_file(args.tokenizer_path)
        arm_res = {'vocab_size': vsz, 'params': summ.get(arm, {}).get('params')}
        t0 = time.time()
        for t, items in task_data.items():
            arm_res[t] = eval_arm_on_task(
                model, kind, vsz, items, tok_bpe if vsz > 259 else None,
                max_len, args.batch, args.device)
            r = arm_res[t]
            print(f"  [{arm}] {t:14s}: acc_bpb={100 * r['acc_bpb']:5.2f}%  "
                  f"acc_raw={100 * r['acc_raw']:5.2f}%  (n={r['n']})", flush=True)
        results[arm] = arm_res
        print(f"Finished {arm} in {time.time() - t0:.1f}s\n", flush=True)
        del model
        if args.device == 'cuda':
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {args.out}")


if __name__ == '__main__':
    main()
