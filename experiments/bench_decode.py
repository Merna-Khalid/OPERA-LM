"""Decode cost against context length: OPERA's Fenwick-incremental decoder
vs a transformer with a KV cache, at matched width and depth.

For each model, bytes are appended one at a time up to --max-ctx; at each
checkpoint length the script records
  - state: elements the decoder carries between steps (OPERA: frontier
    nodes + memories, OperaDecoder.state_numel; transformer: the K and V
    entries actually filled, 2 * layers * t * d), and its fp32 bytes;
  - time: mean wall-clock per appended byte over the --window bytes just
    before the checkpoint.
Weights are random: state size and step time do not depend on training.
Both decoders are checked against their model's full forward first.

  python experiments/bench_decode.py --d 512 --layers 2 --max-ctx 65536 --device cpu

Writes <out>.json and <out>.png (default $OPERA_RUNS/bench_decode_d<d>).
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'opera-chat'))
import repr_study as rs                                                 # noqa: E402
from arm_utils import OUT, _model_kwargs                                # noqa: E402
from opera_lm import (OperaDecoder, OperaSpinorFenwickTree,            # noqa: E402
                      opera_v11_arch_kwargs,
                      opera_gdelta_notree_arch_kwargs)
from opera_transformer_baseline_v2 import (TransformerBaseline,         # noqa: E402
                                           apply_rope, rope_tables,
                                           _rms_norm_last_dim)


def build_opera(d, layers, device, variant=''):
    """Build OPERA at width d and depth layers (eager kernels).
    variant='v11' uses canonical opera_v11_arch_kwargs;
    variant='gdnotree' uses canonical opera_gdelta_notree_arch_kwargs;
    variant='' preserves the legacy fw_ benchmark path.
    """
    if variant == 'v11':
        kw = dict(vocab_size=259, d=d, num_layers=layers,
                  **opera_v11_arch_kwargs(d, layers))
        m = OperaSpinorFenwickTree(**kw)
        return m.to(device).eval()
    if variant == 'gdnotree':
        kw = dict(vocab_size=259, d=d, num_layers=layers,
                  **opera_gdelta_notree_arch_kwargs(d, layers))
        m = OperaSpinorFenwickTree(**kw)
        return m.to(device).eval()
    arm = f'fw_d{d}_L{layers}_bench'
    rs.scale_arm(arm)
    kw = dict(vocab_size=259, d=d, nb=d // 4, num_layers=layers, pe_mode='none',
              fold_mode='left', rot_mode='free', fold_grade=rs.GRADE.get(arm),
              **_model_kwargs(rs.device_kernels(rs.ARCH.get(arm), 'cpu')))
    m = OperaSpinorFenwickTree(**kw)
    with torch.no_grad():                    # make the zero-init memory read live
        for g in m.hmem_gain:
            g.fill_(0.5)
    return m.to(device).eval()


def opera_state_breakdown(dec):
    """Exact element breakdown of OperaDecoder's carried state."""
    out = {}
    def _cnt(obj):
        if obj is None:
            return 0
        if isinstance(obj, list):
            return sum(_cnt(x) for x in obj)
        if hasattr(obj, 'numel'):
            return int(obj.numel())
        return 0
    out['fenwick_frontier_pend'] = _cnt(dec.pend)
    out['fenwick_fold_cache'] = _cnt(getattr(dec, 'fold_cache', None))
    out['last_raw'] = _cnt(dec.last_raw)
    out['hmem_M'] = _cnt(dec.hmem_M)
    out['hmem_kprev'] = _cnt(dec.hmem_kprev)
    out['hmem_yhist'] = _cnt(getattr(dec, 'hmem_yhist', None))
    out['sconv_hist'] = _cnt(getattr(dec, 'sconv_hist', None))
    out['fconv_hist'] = _cnt(getattr(dec, 'fconv_hist', None))
    out['sheaf_prev_prefix'] = _cnt(getattr(dec, 'sheaf_prev_prefix', None))
    out['bstem_hist'] = (_cnt(getattr(dec, 'bstem_uhist', None))
                         + _cnt(getattr(dec, 'bstem_vhist', None)))
    out['other'] = dec.state_numel() - sum(out.values())
    return out


def seek_opera(dec, target_t):
    """Populate OperaDecoder's Fenwick frontier and fixed-size states to match
    stepping exactly target_t bytes (for fast benchmarking at long ctx).
    The Fenwick frontier has one unpaired node at each set bit of target_t.
    """
    m = dec.model
    d = m.d
    dec.reset()
    dec.t = target_t
    dec.chunk_pos = target_t
    if getattr(m, 'tree_mode', 'on') != 'off':
        nbits = target_t.bit_length()
        msb = nbits - 1
        use_fc = bool(getattr(dec, 'cache_fold', False))
        if use_fc:
            dec.fold_cache = [[] for _ in range(m.num_layers)]
        for l in range(m.num_layers):
            dec.pend[l] = [
                (torch.zeros(d, device=dec.device) if ((target_t >> k) & 1) else None)
                for k in range(nbits)
            ]
            dec.count[l] = [target_t >> k for k in range(nbits)]
            dec.last_raw[l] = [None] * nbits
            if use_fc:
                dec.fold_cache[l] = [
                    (torch.zeros(d, device=dec.device) if (k < msb and ((target_t >> k) & 1)) else None)
                    for k in range(nbits)
                ]
    # Warm up fixed-size conv histories / hmem_yhist with 1 real byte? No, allocate
    # the exact carried shapes that append() populates on step >= K.
    if getattr(m, 'byte_stem_dim', 0) > 0:
        ds = m.byte_stem_dim
        dec.bstem_uhist = torch.zeros(m.byte_stem_conv_u.shape[1], ds,
                                      dtype=torch.float32, device=dec.device)
        dec.bstem_vhist = torch.zeros(m.byte_stem_conv_v.shape[1], ds,
                                      dtype=torch.float32, device=dec.device)
    if dec.sconv_hist is not None:
        K_s = m.stream_conv_w[0].shape[1]
        dec.sconv_hist = [torch.zeros(K_s, d, dtype=torch.float32, device=dec.device)
                          for _ in range(m.num_layers)]
    if getattr(dec, 'hmem_yhist', None) is not None:
        K_h = m.hmem_conv_w[0].shape[1]
        C_h = m.hmem_conv_w[0].shape[0]
        dec.hmem_yhist = [torch.zeros(K_h, C_h, dtype=torch.float32, device=dec.device)
                          for _ in range(m.num_layers)]


class KVDecoder:
    """KV-cache decoding for TransformerBaseline: one query per step
    against the cached keys/values of every earlier position. Same ops as
    Block.forward (qk_norm, RoPE at the absolute position, soft cap)."""

    def __init__(self, model, max_ctx):
        self.m = model
        p = next(model.parameters())
        H, hd = model.nheads, model.hd
        self.K = [p.new_zeros(1, H, max_ctx, hd) for _ in model.blocks]
        self.V = [p.new_zeros(1, H, max_ctx, hd) for _ in model.blocks]
        self.rope = (rope_tables(max_ctx, hd, p.device)
                     if model.pe_mode == 'rope' else None)
        self.t = 0

    def state_numel(self):
        return 2 * len(self.m.blocks) * self.t * self.m.d

    @torch.no_grad()
    def append(self, token_id):
        m, t = self.m, self.t
        x = m.word_emb(torch.tensor([[token_id]], device=self.K[0].device))
        if m.pe_mode in ('sin', 'learned'):
            raise NotImplementedError('bench uses rope/nope transformers')
        for i, blk in enumerate(m.blocks):
            h = blk.ln1(x)
            q, k, v = blk.qkv(h).reshape(1, 1, 3, blk.nheads, blk.hd).unbind(2)
            q, k, v = (z.transpose(1, 2) for z in (q, k, v))     # [1,H,1,hd]
            if blk.qk_norm:
                q = _rms_norm_last_dim(q, blk.q_norm_gain)
                k = _rms_norm_last_dim(k, blk.k_norm_gain)
            if self.rope is not None:
                cos, sin = self.rope
                q = apply_rope(q, cos[t:t + 1], sin[t:t + 1])
                k = apply_rope(k, cos[t:t + 1], sin[t:t + 1])
            self.K[i][:, :, t:t + 1] = k
            self.V[i][:, :, t:t + 1] = v
            Kc, Vc = self.K[i][:, :, :t + 1], self.V[i][:, :, :t + 1]
            if blk.attn_logit_cap:
                s = (q.float() @ Kc.float().transpose(-2, -1)) * blk.hd ** -0.5
                s = blk.attn_logit_cap * torch.tanh(s / blk.attn_logit_cap)
                att = torch.softmax(s, -1).to(Vc.dtype) @ Vc
            else:
                att = F.scaled_dot_product_attention(q, Kc, Vc)
            x = x + blk.proj(att.transpose(1, 2).reshape(1, 1, m.d))
            x = x + blk.ffn(blk.ln2(x))
        lg = m.head(m.ln_f(x))
        if m.logit_scale is not None:
            lg = lg * m.logit_scale
        self.t += 1
        return lg[0, 0]


def check_exact(name, dec, full_logits, toks):
    err = 0.0
    for t, tid in enumerate(toks):
        err = max(err, (dec.append(int(tid)) - full_logits[t]).abs().max().item())
    print(f'  {name}: decoder vs full forward over T={len(toks)}: max err {err:.1e}',
          flush=True)
    assert err < 1e-3, f'{name} decoder is not exact'


def run(name, make_dec, checkpoints, window, gen, fast_seek=False):
    """State is the MAXIMUM over the window before each checkpoint: OPERA's
    frontier holds popcount(t) nodes, so at a power of two it collapses to
    one node and a point sample there would understate it."""
    if not fast_seek:
        dec = make_dec()
        rows, t_prev, peak, peak_bd = [], None, 0, None
        marks = set(checkpoints)
        starts = {c - window for c in checkpoints}
        for t in range(1, max(checkpoints) + 1):
            if t - 1 in starts:
                t_prev = time.perf_counter()
                peak, peak_bd, step_s = 0, None, 0.0
            if t_prev is not None:
                t0 = time.perf_counter()
                dec.append(int(torch.randint(3, 259, (1,), generator=gen)))
                step_s += time.perf_counter() - t0
                sn = dec.state_numel()
                if sn >= peak:
                    peak = sn
                    if isinstance(dec, OperaDecoder):
                        peak_bd = opera_state_breakdown(dec)
            else:
                dec.append(int(torch.randint(3, 259, (1,), generator=gen)))
            if t in marks:
                ms = step_s / window * 1e3
                n = peak
                t_prev = None
                rec = dict(ctx=t, state_numel=n,
                           state_mib=n * 4 / 2**20,
                           state_mib_bf16=n * 2 / 2**20,
                           ms_per_byte=ms)
                if peak_bd is not None:
                    rec['breakdown'] = peak_bd
                rows.append(rec)
                print(f'  {name:12s} ctx {t:7d}  state {n:>11,} el '
                      f'({n * 4 / 2**20:9.3f} MiB fp32 / {n * 2 / 2**20:8.3f} MiB bf16)  '
                      f'{ms:7.2f} ms/byte', flush=True)
        return rows

    rows = []
    for c in checkpoints:
        dec = make_dec()
        t_seek = c - window
        if isinstance(dec, OperaDecoder):
            seek_opera(dec, t_seek)
        else:
            dec.t = t_seek
        # Warm 2 bytes untimed to avoid first-call overhead skew
        peak, peak_bd, step_s = 0, None, 0.0
        for _ in range(window):
            tok = int(torch.randint(3, 259, (1,), generator=gen))
            t0 = time.perf_counter()
            dec.append(tok)
            step_s += time.perf_counter() - t0
            sn = dec.state_numel()
            if sn >= peak:
                peak = sn
                if isinstance(dec, OperaDecoder):
                    peak_bd = opera_state_breakdown(dec)
        ms = step_s / window * 1e3
        n = peak
        rec = dict(ctx=c, state_numel=n,
                   state_mib=n * 4 / 2**20,
                   state_mib_bf16=n * 2 / 2**20,
                   ms_per_byte=ms)
        if peak_bd is not None:
            rec['breakdown'] = peak_bd
        rows.append(rec)
        print(f'  {name:12s} ctx {c:7d}  state {n:>11,} el '
              f'({n * 4 / 2**20:9.3f} MiB fp32 / {n * 2 / 2**20:8.3f} MiB bf16)  '
              f'{ms:7.2f} ms/byte', flush=True)
    return rows


def detect_cpu_model():
    """Return a concise CPU model string when available."""
    if sys.platform == 'darwin':
        try:
            out = subprocess.check_output(
                ['sysctl', '-n', 'machdep.cpu.brand_string'],
                text=True, stderr=subprocess.DEVNULL).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or ''


def plot_decode_results(data, out_png):
    """Plot state size (fp32 executed + bf16-equivalent storage) and latency."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    meta = data['meta']
    res = data['rows']
    vlabel = meta.get('variant') or 'legacy-fw'
    d = meta['d']
    layers = meta['layers']
    device = meta.get('device', 'cpu')
    tf_pe = meta.get('tf_pe', 'rope')
    fast_seek = meta.get('fast_seek', False)
    threads = meta.get('threads', 0)
    cpu_model = meta.get('cpu_model', '')

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    xs_o = [r['ctx'] for r in res['OPERA']]
    xs_t = [r['ctx'] for r in res['transformer']]
    lbl_o = f'OPERA-Byte ({vlabel})' if vlabel != 'legacy-fw' else 'OPERA (Fenwick decoder)'
    axes[0].plot(xs_o, [r['state_mib'] for r in res['OPERA']], 'o-', color='C0',
                 label=f'{lbl_o} (fp32)')
    axes[0].plot(xs_o, [r['state_mib_bf16'] for r in res['OPERA']], 's--', color='C0',
                 alpha=0.55, label=f'{lbl_o} (bf16-equiv storage)')
    axes[0].plot(xs_t, [r['state_mib'] for r in res['transformer']], 'o-', color='C1',
                 label=f'Transformer KV ({tf_pe}, fp32)')
    axes[0].plot(xs_t, [r['state_mib_bf16'] for r in res['transformer']], 's--', color='C1',
                 alpha=0.55, label=f'Transformer KV ({tf_pe}, bf16-equiv storage)')
    axes[1].plot(xs_o, [r['ms_per_byte'] for r in res['OPERA']], 'o-', color='C0',
                 label=lbl_o)
    axes[1].plot(xs_t, [r['ms_per_byte'] for r in res['transformer']], 'o-', color='C1',
                 label=f'Transformer KV ({tf_pe})')
    hw_parts = []
    if device == 'cpu' and cpu_model:
        hw_parts.append(f'{cpu_model} CPU')
    else:
        hw_parts.append(device)
    if device == 'cpu' and threads:
        hw_parts.append(f'{threads} threads')
    hw_str = ', '.join(hw_parts)
    axes[0].set_ylabel('carried decoder state (MiB)')
    axes[1].set_ylabel('time per appended byte (ms)')
    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_xlabel('context length (bytes)')
        ax.grid(alpha=0.3, which='both')
    axes[0].set_yscale('log')
    axes[0].legend(fontsize=7.6, loc='upper left')
    axes[1].legend(fontsize=8.0, loc='upper left')
    mode_tag = 'fast-seek timed' if fast_seek else 'sequential'
    fig.suptitle(
        f'Incremental decode state & latency ({vlabel}, d={d}, L={layers}, '
        f'{hw_str}, fp32, {mode_tag})',
        fontsize=9.8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print('wrote', out_png)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--d', type=int, default=512)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--variant', default='', choices=['', 'v11', 'gdnotree'])
    p.add_argument('--max-ctx', type=int, default=65536)
    p.add_argument('--window', type=int, default=128,
                   help='bytes timed before each checkpoint')
    p.add_argument('--fast-seek', action='store_true',
                   help='seek Fenwick frontier / KV cache to ctx-window for timing')
    p.add_argument('--tf-pe', default='rope', choices=['rope', 'nope'])
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=0, help='torch threads (0 = default)')
    p.add_argument('--cache-fold', action='store_true',
                   help='enable O(1)-carry Fenwick prefix fold caching in OperaDecoder')
    p.add_argument('--cuda-graph', action='store_true',
                   help='enable per-carry-depth CUDA Graph replay in OperaDecoder (CUDA only)')
    p.add_argument('--no-fast', '--legacy', dest='no_fast', action='store_true',
                   help='disable pre-packed _FastStepEngine in OperaDecoder (reproduces legacy eager timings)')
    p.add_argument('--cpu-label', default='', help='override recorded CPU model label')
    p.add_argument('--replot-json', default='',
                   help='skip benchmarking and regenerate <out>.png from an existing JSON file')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    if a.replot_json:
        data = json.load(open(a.replot_json))
        if a.cpu_label:
            data['meta']['cpu_model'] = a.cpu_label
        out_png = (a.out + '.png') if a.out else os.path.splitext(a.replot_json)[0] + '.png'
        plot_decode_results(data, out_png)
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    out = a.out or os.path.join(OUT, f'bench_decode_d{a.d}')
    torch.manual_seed(0)

    opera = build_opera(a.d, a.layers, a.device, variant=a.variant)
    tf = TransformerBaseline(259, d=a.d, nheads=max(1, a.d // 64),
                             num_layers=a.layers, pe_mode=a.tf_pe).to(a.device).eval()
    n_op = sum(p.numel() for p in opera.parameters())
    n_tf = sum(p.numel() for p in tf.parameters())
    vlabel = a.variant or 'legacy-fw'
    print(f'OPERA ({vlabel}) d{a.d} L{a.layers}: {n_op / 1e6:.2f}M params; transformer '
          f'({a.tf_pe}, {a.d // 64} heads): {n_tf / 1e6:.2f}M params; device {a.device}',
          flush=True)

    # Exactness in full fp32: opera_lm.model turns on TF32 matmuls on CUDA,
    # and the decoder's single-row matmuls round differently from the
    # batched forward's (~1e-3 under TF32 -- a precision setting, not a
    # decoder error; device_check.py / triton_kernel --test do the same).
    # Timing below runs under the restored default.
    prec = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
            torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    toks = torch.randint(3, 259, (1, 300))
    def _make_opera_dec():
        return OperaDecoder(opera, fast=not a.no_fast,
                            cache_fold=a.cache_fold, cuda_graph=a.cuda_graph)

    with torch.no_grad():
        lo = opera(toks.to(a.device), torch.tensor([300], device=a.device)).logits[-1][0]
        lt = tf(toks.to(a.device), torch.tensor([300], device=a.device))[-1][0]
    check_exact('OPERA', _make_opera_dec(), lo, toks[0])
    check_exact('transformer', KVDecoder(tf, 300), lt, toks[0])
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prec[:2]
    torch.set_float32_matmul_precision(prec[2])

    ck = sorted({min(a.max_ctx, 2 ** k) for k in range(8, int(math.log2(a.max_ctx)) + 1)}
                | {a.max_ctx})
    ck = [c for c in ck if c > a.window]
    if a.fast_seek:
        # Assert fast-seek state_numel matches full sequential stepping at c=256 and c=512
        seq_ref = run('OPERA-seqchk', _make_opera_dec, [256, 512],
                      a.window, torch.Generator().manual_seed(99), fast_seek=False)
        seek_chk = run('OPERA-skchk', _make_opera_dec, [256, 512],
                       a.window, torch.Generator().manual_seed(99), fast_seek=True)
        for r_seq, r_sk in zip(seq_ref, seek_chk):
            assert r_seq['state_numel'] == r_sk['state_numel'], (
                f"fast-seek mismatch at ctx={r_seq['ctx']}: "
                f"seq={r_seq['state_numel']} vs seek={r_sk['state_numel']}")
            assert r_seq['breakdown'] == r_sk['breakdown'], (
                f"fast-seek breakdown mismatch at ctx={r_seq['ctx']}: "
                f"seq={r_seq['breakdown']} vs seek={r_sk['breakdown']}")
        print('  fast-seek parity PASS: state_numel and breakdown identical at ctx=256, 512',
              flush=True)

    res = {}
    for name, make in (('OPERA', _make_opera_dec),
                       ('transformer', lambda: KVDecoder(tf, a.max_ctx))):
        res[name] = run(name, make, ck, a.window,
                        torch.Generator().manual_seed(1), fast_seek=a.fast_seek)

    cpu_model = a.cpu_label or (detect_cpu_model() if a.device == 'cpu' else '')
    meta = dict(d=a.d, layers=a.layers, variant=vlabel, device=a.device,
                cpu_model=cpu_model,
                dtype='float32 (bf16 column = 2-byte/element equivalent storage)',
                tf_pe=a.tf_pe, fast_seek=a.fast_seek,
                fast=not a.no_fast,
                cache_fold=bool(a.cache_fold),
                cuda_graph=bool(a.cuda_graph),
                params=dict(opera=n_op, transformer=n_tf), window=a.window,
                threads=torch.get_num_threads(),
                note='random weights; state = peak elements carried between steps over window; '
                     'transformer state counts filled K/V entries only')
    data = dict(meta=meta, rows=res)
    json.dump(data, open(out + '.json', 'w'), indent=1)
    print('wrote', out + '.json')

    plot_decode_results(data, out + '.png')


if __name__ == '__main__':
    main()
