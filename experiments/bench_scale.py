"""Training-step throughput of the gated-memory OPERA model across sizes
(Recall research §8c): width d, layers L, batch B at T=1024, one full
step = forward + backward + Muon/AdamW update, bf16 autocast, the same
kernel backend and torch.compile policy as train() on that device.

L > 2 uses the additive residual with GPT-2 init scaling
(resid_mode='add', resid_init_scale='auto'); L = 2 is the incumbent
blend residual. Memory slots = d / 4 (as in every memory arm).

  python experiments/bench_scale.py                       # default grid
  python experiments/bench_scale.py --grid 1024x4x32 1536x4x32
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from opera_lm import (OperaSpinorFenwickTree, opera_v11_arch_kwargs,
                      opera_gdelta_notree_arch_kwargs)          # noqa: E402
from opera_lm.losses import lm_loss, train_lm_loss, mtp_loss    # noqa: E402
from opera_lm.muon import Muon, split_muon_params               # noqa: E402

DEFAULT_GRID = ['768x2x8', '768x2x32', '1024x2x32', '1024x4x32',
                '1536x2x32', '1536x4x32', '2048x4x16', '1024x8x32']
V11_DEFAULT_GRID = ['320x3x32', '512x3x32', '384x6x32', '768x3x32', '1024x3x32']


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def bench(d, L, B, device, compile_model, reps, T=1024, variant='', grad_checkpoint='', use_triton_v3=False):
    vtoks = (variant or '').strip('_').split('_')
    is_notree = ('gdnotree' in vtoks)
    is_v11 = (is_notree or 'v11' in vtoks or 'v10tok' in vtoks)
    if is_notree:
        kw = dict(vocab_size=259, d=d, num_layers=L,
                  **opera_gdelta_notree_arch_kwargs(d, L),
                  use_metal=(device == 'mps'), use_triton=(device == 'cuda'))
    elif is_v11:
        kw = dict(vocab_size=259, d=d, num_layers=L,
                  **opera_v11_arch_kwargs(d, L, token_mode=('v10tok' in vtoks)),
                  use_metal=(device == 'mps'), use_triton=(device == 'cuda'))
    else:
        kw = dict(vocab_size=259, d=d, nb=d // 4, num_layers=L, pe_mode='none',
                  fold_mode='left', rot_mode='free', head_mode='stream',
                  fold_impl='downsweep', hmem_nb=d // 4, hmem_decay='gated',
                  use_metal=(device == 'mps'), use_triton=(device == 'cuda'))
        if L > 2:
            kw.update(resid_mode='add', resid_init_scale='auto')
    if grad_checkpoint:
        kw['grad_checkpoint'] = grad_checkpoint
    if use_triton_v3:
        kw['use_triton_v3'] = True
    if compile_model:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = max(64, getattr(_dynamo.config, 'recompile_limit', 8))
    torch.manual_seed(0)
    model = OperaSpinorFenwickTree(**kw).to(device)
    mtp_adapters = (nn.ModuleList(
        [nn.Sequential(nn.RMSNorm(d, eps=1e-6), nn.Linear(d, d, bias=False))
         for _ in range(3)]).to(device)
        if is_v11 else None)
    params = sum(p.numel() for p in model.parameters())
    if mtp_adapters is not None:
        params += sum(p.numel() for p in mtp_adapters.parameters())
    muon_np, adam_np = split_muon_params(model, ('fusion_gate',))
    adam_p = [p for _, p in adam_np] + (list(mtp_adapters.parameters()) if mtp_adapters else [])
    opt = Muon([{'params': [p for _, p in muon_np], 'use_muon': True,
                 'lr': 0.02, 'weight_decay': 0.01},
                {'params': adam_p, 'use_muon': False,
                 'lr': 1e-3}])
    fwd = torch.compile(model) if compile_model else model
    tok = torch.randint(3, 259, (B, T), device=device)
    lens = torch.full((B,), T, device=device)
    amp = torch.bfloat16

    def step():
        with torch.autocast(device, dtype=amp, enabled=device != 'cpu'):
            out = fwd(tok, lens, return_states=is_v11, head_last_only=is_v11)
            if is_v11:
                loss, _, _ = train_lm_loss(
                    model, out.states, tok, lens,
                    aux_weight=0.0, aux_frac=0.25, final_logits=out.logits[0])
                loss = loss + 0.3 * mtp_loss(
                    model, mtp_adapters, out.states[-1], tok, lens)
            else:
                loss, _, _ = lm_loss(out.logits, tok, lens)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    t0 = time.time()
    for _ in range(3):
        step()
    sync(device)
    warm = time.time() - t0
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(reps):
        t = time.time()
        step()
        sync(device)
        ts.append(time.time() - t)
    ts.sort()
    ms = 1000 * ts[len(ts) // 2]
    peak = (torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda'
            else torch.mps.driver_allocated_memory() / 2**30 if device == 'mps'
            else float('nan'))
    del model, fwd, opt, mtp_adapters
    if compile_model:
        import torch._dynamo as _dynamo
        _dynamo.reset()
    if device == 'cuda':
        torch.cuda.empty_cache()
    elif device == 'mps':
        torch.mps.empty_cache()
    return dict(d=d, L=L, B=B, T=T, params=params, ms=ms, tok_s=B * T / ms * 1000,
                peak_gib=peak, warmup_s=warm, variant=(variant or 'legacy'),
                grad_checkpoint=grad_checkpoint, use_triton_v3=bool(use_triton_v3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid', nargs='+', default=None,
                   help='entries dxLxB')
    p.add_argument('--variant', default='',
                   help='architecture variant ("" = legacy, "v11", "gdnotree")')
    p.add_argument('--grad-checkpoint', default='', choices=['', 'layer', 'level'],
                   help='activation checkpointing mode ("layer" for deep/large models)')
    p.add_argument('--seq-len', type=int, default=1024, help='sequence length T')
    p.add_argument('--device', default=None)
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--reps', type=int, default=10)
    p.add_argument('--triton-v3', action='store_true',
                   help='benchmark Flash-OPERA (use_triton_v3=True)')
    p.add_argument('--compare-v3', action='store_true',
                   help='run v2 and Flash-OPERA v3 back-to-back and print speedup')
    p.add_argument('--out', default=None, help='append results as JSON lines')
    args = p.parse_args()
    vtoks = (args.variant or '').strip('_').split('_')
    grid = args.grid or (V11_DEFAULT_GRID if ('v11' in vtoks or 'gdnotree' in vtoks) else DEFAULT_GRID)
    dev = args.device or ('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    compile_model = dev == 'cuda' and not args.no_compile
    if compile_model:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = 64     # as train(): per-layer graphs
    if dev == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    mode_lbl = ('compare(v2 vs v3)' if args.compare_v3 else ('v3' if args.triton_v3 else 'v2'))
    print(f"device {dev}, compile {compile_model}, T={args.seq_len}, variant={args.variant or 'legacy'}, "
          f"ckpt={args.grad_checkpoint or 'off'}, kernels={mode_lbl}", flush=True)
    for g in grid:
        d, L, B = (int(x) for x in g.split('x'))
        modes = [False, True] if args.compare_v3 else [bool(args.triton_v3)]
        res_pair = []
        for v3 in modes:
            try:
                r = bench(d, L, B, dev, compile_model, args.reps, T=args.seq_len,
                          variant=args.variant, grad_checkpoint=args.grad_checkpoint,
                          use_triton_v3=v3)
            except torch.OutOfMemoryError:
                print(f"d{d} L{L} B{B} (v3={v3}): OOM", flush=True)
                torch.cuda.empty_cache()
                continue
            res_pair.append(r)
            tag_k = 'v3' if v3 else 'v2'
            print(f"[{tag_k}] d{d:5d} L{L} B{B:3d}  params {r['params'] / 1e6:6.1f}M  "
                  f"step {r['ms']:7.0f} ms  {r['tok_s'] / 1e3:7.1f}k tok/s  "
                  f"peak {r['peak_gib']:5.1f} GiB  (warmup {r['warmup_s']:.0f}s)",
                  flush=True)
            if args.out:
                with open(args.out, 'a') as f:
                    f.write(json.dumps(r) + '\n')
        if args.compare_v3 and len(res_pair) == 2:
            r2, r3 = res_pair
            spd = r2['ms'] / max(r3['ms'], 1e-6)
            dvram = r2['peak_gib'] - r3['peak_gib']
            print(f"  => d{d} L{L} B{B}: Flash-OPERA v3 speedup = {spd:.2f}x ({r2['ms']:.0f} -> {r3['ms']:.0f} ms), "
                  f"VRAM saved = {dvram:+.1f} GiB", flush=True)


if __name__ == '__main__':
    main()
