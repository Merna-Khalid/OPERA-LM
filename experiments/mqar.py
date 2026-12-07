"""Multi-query associative recall (MQAR; Arora et al., Zoology, arXiv
2312.04927) for OPERA -- the direct test of in-context recall
(docs/OPERA_Recall_Research_2026-09-24.md §5 step 1). Measurement only.

Sequence layout (length T):
    k1 v1 k2 v2 ... kN vN | filler ... q ... filler ... q ...
The first 2N tokens bind N distinct keys to N distinct values. The rest is
random filler tokens, with each of the N keys re-inserted once as a query
at a random later position; the target at a query position (the next
token) is that key's value. Loss and accuracy are computed ONLY at query
positions. Vocabularies are disjoint: keys [KEY0, KEY0+NK), values
[VAL0, VAL0+NV), filler [FIL0, FIL0+NF); 0 = pad.

Reading the accuracy:
    ~1/NV : the model does not use the context at all
    ~1/N  : it knows the answer is one of the N values it saw, but cannot
            bind the queried key to its value (no recall)
    ~1    : recall

Two-hop variant (--hops 2), the depth test:
    k1 a1 ... kN aN | a_s1 b_s1 ... a_sN b_sN | filler ... q ... q ...
The first block binds each key to a middle token a, the second block (in
shuffled order) binds each a to a value b. A query re-inserts a key; the
target is b. One memory read returns a from k; reaching b needs a second
read keyed on the RETRIEVED a, i.e. a second layer. Middle tokens have
their own vocabulary range [MID0, MID0+NM), appended after the filler so
the one-hop vocabulary (and its results) are unchanged.
--target mid keeps the two-hop layout but asks for a (one hop): the
control that separates "depth cannot chain" from "the memory is too
noisy with 2N stored pairs".

Usage:
  python experiments/mqar.py [--d 256] [--layers 2] [--steps 4000]
      [--T 256] [--pairs 4 8 16 32] [--batch 64] [--device mps]
      [--hops 2] [--target mid]
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from opera_lm import OperaSpinorFenwickTree            # noqa: E402
from opera_lm.muon import Muon, split_muon_params      # noqa: E402

NK, NV, NF = 512, 512, 64
KEY0, VAL0 = 1, 1 + NK
FIL0 = VAL0 + NV
VOCAB = FIL0 + NF
NM = 512
MID0 = VOCAB                      # two-hop only; one-hop vocab unchanged


def make_batch(B, T, N, g, device, hops=1, target='value', with_mid=False):
    """ids [B, T], query mask [B, T] (True where the NEXT token is a
    recalled value), and the key->query distance at each query."""
    if hops == 2:
        out = _make_batch_2hop(B, T, N, g, device, target)
        return out if with_mid else out[:3]
    ids = torch.randint(FIL0, FIL0 + NF, (B, T), generator=g)
    qmask = torch.zeros(B, T, dtype=torch.bool)
    dist = torch.zeros(B, T, dtype=torch.long)
    for b in range(B):
        keys = torch.randperm(NK, generator=g)[:N] + KEY0
        vals = torch.randperm(NV, generator=g)[:N] + VAL0
        ids[b, 0:2 * N:2] = keys
        ids[b, 1:2 * N:2] = vals
        # query positions: distinct EVEN offsets after the pairs, so every
        # answer slot (p+1) is odd and can never be another query's slot
        slots = (T - 2 * N - 1) // 2
        assert slots >= N, "sequence too short for this many pairs"
        qpos = 2 * torch.randperm(slots, generator=g)[:N] + 2 * N
        for i in range(N):
            p = int(qpos[i])
            ids[b, p] = keys[i]
            ids[b, p + 1] = vals[i]          # the answer, also as next input
            qmask[b, p] = True
            dist[b, p] = p - 2 * i           # from the key's first position
    return ids.to(device), qmask.to(device), dist.to(device)


def _make_batch_2hop(B, T, N, g, device, target):
    ids = torch.randint(FIL0, FIL0 + NF, (B, T), generator=g)
    qmask = torch.zeros(B, T, dtype=torch.bool)
    dist = torch.zeros(B, T, dtype=torch.long)
    midt = torch.zeros(B, T, dtype=torch.long)   # hop-1 answer at each query
    for b in range(B):
        keys = torch.randperm(NK, generator=g)[:N] + KEY0
        mids = torch.randperm(NM, generator=g)[:N] + MID0
        vals = torch.randperm(NV, generator=g)[:N] + VAL0
        ids[b, 0:2 * N:2] = keys
        ids[b, 1:2 * N:2] = mids
        order = torch.randperm(N, generator=g)       # second block shuffled
        ids[b, 2 * N:4 * N:2] = mids[order]
        ids[b, 2 * N + 1:4 * N:2] = vals[order]
        slots = (T - 4 * N - 1) // 2
        assert slots >= N, "sequence too short for this many pairs"
        qpos = 2 * torch.randperm(slots, generator=g)[:N] + 4 * N
        ans = mids if target == 'mid' else vals
        for i in range(N):
            p = int(qpos[i])
            ids[b, p] = keys[i]
            ids[b, p + 1] = ans[i]
            qmask[b, p] = True
            dist[b, p] = p - 2 * i
            midt[b, p] = mids[i]
    return ids.to(device), qmask.to(device), dist.to(device), midt.to(device)


def _forward_logits(model, ids_d, lens, head_last_only=True, return_states=False):
    if isinstance(model, OperaSpinorFenwickTree):
        return model(ids_d, lens, head_last_only=head_last_only,
                     return_states=return_states)
    return model(ids_d, lens)


def evaluate(model, T, N, device, n=512, seed=123, control=False, hops=1,
             target='value'):
    g = torch.Generator().manual_seed(seed + N)
    correct = total = 0
    bydist = {}
    model.eval()
    with torch.no_grad():
        for _ in range(n // 64):
            ids, qm, dist = make_batch(64, T, N, g, 'cpu', hops, target)
            ids_d = ids.to(device)
            lens = torch.full((64,), T, device=device)
            out = _forward_logits(model, ids_d, lens, head_last_only=True)
            raw = out[-1] if isinstance(out, list) else out.logits[-1]
            logits = raw.float().cpu()
            pred = logits.argmax(-1)
            tgt = (torch.roll(ids, 1, dims=1) if control
                   else torch.roll(ids, -1, dims=1))
            ok = (pred == tgt) & qm
            correct += ok.sum().item()
            total += qm.sum().item()
            for lo, hi in ((0, 32), (32, 64), (64, 128), (128, 256), (256, 10 ** 9)):
                sel = qm & (dist >= lo) & (dist < hi)
                if sel.any():
                    c, t = bydist.get(lo, (0, 0))
                    bydist[lo] = (c + (ok & sel).sum().item(), t + sel.sum().item())
    model.train()
    return correct / max(total, 1), {k: c / t for k, (c, t) in sorted(bydist.items())}


def key_diagnostic(model, T, N, device, seed=777):
    """Two-hop only. For each layer's memory: mean key similarity (per-slot
    unit-quaternion dot, averaged over slots; 1 = identical keys) between
    the READ key at a query position and the WRITE keys that bound
      own_k  : the query key's own pair in block 1   (retrieves the middle)
      oth_k  : other keys in block 1
      own_a  : the matching middle token in block 2   (retrieves the VALUE:
               the second hop needs this one high, in some layer)
      oth_a  : other middle tokens in block 2
    plus the mean write gate at block-2 value positions."""
    g = torch.Generator().manual_seed(seed)
    ids, qm, _, midt = make_batch(64, T, N, g, device, 2, 'value', with_mid=True)
    lens = torch.full((64,), T, device=device)
    cap = {}
    orig = model._hmem_read

    def spy(x, layer_idx):
        cap[layer_idx] = x.detach()
        return orig(x, layer_idx)
    model._hmem_read = spy
    model.eval()
    with torch.no_grad():
        model(ids, lens, head_last_only=True)
    model._hmem_read = orig
    model.train()
    out = {}
    for li, x in sorted(cap.items()):
        with torch.no_grad():
            k, _, w = model._hmem_parts(x.float(), li)
        k = k.cpu()
        w = w.cpu()
        acc = {'own_k': [], 'oth_k': [], 'own_a': [], 'oth_a': []}
        idc = ids.cpu()
        for b, pq in qm.cpu().nonzero().tolist():
            sim = (k[b, pq][None] * k[b, :4 * N]).sum(-1).mean(-1)   # [4N]
            kpos = (idc[b, 0:2 * N:2] == idc[b, pq]).nonzero().item() * 2
            apos = 2 * N + 2 * (idc[b, 2 * N:4 * N:2]
                                == midt[b, pq].item()).nonzero().item()
            m1 = torch.zeros(4 * N, dtype=torch.bool)
            m1[0:2 * N:2] = True
            m2 = torch.zeros(4 * N, dtype=torch.bool)
            m2[2 * N:4 * N:2] = True
            acc['own_k'].append(sim[kpos].item())
            acc['own_a'].append(sim[apos].item())
            m1[kpos] = False
            m2[apos] = False
            acc['oth_k'].append(sim[m1].mean().item())
            acc['oth_a'].append(sim[m2].mean().item())
        r = {a: sum(v) / len(v) for a, v in acc.items()}
        r['write_gate_block2_vals'] = w[:, 2 * N + 1:4 * N:2].mean().item()
        r['write_gate_block1_vals'] = w[:, 1:2 * N:2].mean().item()
        out[li] = r
        print(f"  key diag N={N} layer {li + 1}: " + "  ".join(
            f"{a} {v:+.3f}" for a, v in r.items()), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--d', type=int, default=256)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--T', type=int, default=256)
    p.add_argument('--pairs', type=int, nargs='+', default=[4, 8, 16, 32])
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--device', default='mps')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='opera_base')
    p.add_argument('--hmem-nb', type=int, default=0,
                   help='quaternion holographic memory slots per layer (0 = off)')
    p.add_argument('--hmem-decay', default='none', choices=['none', 'fixed', 'gated'])
    p.add_argument('--hmem-conv', type=int, default=0,
                   help='short causal conv width on the memory projection (0 = off)')
    p.add_argument('--control', action='store_true',
                   help='pipeline sanity check: at the same query positions '
                        'the target is the PREVIOUS token (purely local copy, '
                        'no key->value binding needed)')
    p.add_argument('--hops', type=int, default=1, choices=[1, 2],
                   help='2: key -> middle -> value chains (the depth test)')
    p.add_argument('--target', default='value', choices=['value', 'mid'],
                   help="with --hops 2: 'mid' asks for the middle token "
                        "(one hop in the two-hop layout; fidelity control)")
    p.add_argument('--mid-aux', type=float, default=0.0,
                   help='two-hop only: weight of a loss asking LAYER 1 to '
                        'output the middle token at each query (a '
                        'diagnostic: hands layer 2 a solved first hop)')
    p.add_argument('--mid-probe', action='store_true',
                   help='apply --mid-aux through a SEPARATE linear probe on '
                        'the layer-1 stream instead of the shared head')
    p.add_argument('--diag', action='store_true',
                   help='two-hop: print per-layer memory key similarities')
    p.add_argument('--save', default='',
                   help='path to save the trained state_dict (small)')
    p.add_argument('--hmem-chain', action='store_true',
                   help='experimental: chainable memory (see model.py)')
    p.add_argument('--tie', action='store_true',
                   help='tie embedding and head (a retrieved token is then '
                        'written in the same code as an input token)')
    p.add_argument('--resid', default='blend', choices=['blend', 'add'],
                   help="'add': additive pre-norm residual, 1/sqrt(2L) init")
    p.add_argument('--hmem-rule', default='hebbian',
                   choices=['hebbian', 'yaad_l2', 'yaad_huber', 'gdelta'])
    p.add_argument('--hmem-chunk', type=int, default=16)
    p.add_argument('--hmem-delta-p', type=int, default=4)
    p.add_argument('--hmem-delta-beta-max', type=float, default=1.0)
    p.add_argument('--hmem-cms', default='',
                   help="dyadic banks as '0:32,3:16,6:16' (empty = off)")
    p.add_argument('--hmem-key-src', default='current', choices=['current', 'prefix'])
    p.add_argument('--hmem-rank', type=int, default=0)
    p.add_argument('--hmem-fg-rank', type=int, default=0)
    p.add_argument('--arch', default='opera', choices=['opera', 'transformer'])
    p.add_argument('--node-product', default='quaternion',
                   choices=['quaternion', 'none'])
    p.add_argument('--stream-conv', type=int, default=0)
    p.add_argument('--trim-fusion-gate', action='store_true')
    p.add_argument('--nheads', type=int, default=0,
                   help='transformer attention heads (default max(1, d // 64))')
    args = p.parse_args()
    hmem_cms = (tuple(tuple(int(x) for x in part.split(':'))
                      for part in args.hmem_cms.split(',') if part)
                if args.hmem_cms else None)
    dev = args.device
    vocab = VOCAB + (NM if args.hops == 2 else 0)
    torch.manual_seed(args.seed)
    if args.arch == 'transformer':
        sys.path.insert(0, os.path.join(ROOT, 'opera-chat'))
        from opera_transformer_baseline_v2 import TransformerBaseline
        nh = args.nheads or max(1, args.d // 64)
        model = TransformerBaseline(
            vocab, d=args.d, nheads=nh, num_layers=args.layers,
            pe_mode='rope', max_pe_len=args.T, tie=args.tie,
            qk_norm=True).to(dev)
        decay = [q for n, q in model.named_parameters()
                 if q.ndim >= 2 and not getattr(q, '_no_weight_decay', False)
                 and 'emb' not in n.lower()]
        no_decay = [q for n, q in model.named_parameters()
                    if not (q.ndim >= 2 and not getattr(q, '_no_weight_decay', False)
                            and 'emb' not in n.lower())]
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                                 {'params': no_decay, 'weight_decay': 0.0}],
                                lr=3e-3, betas=(0.9, 0.95), foreach=True)
        probe = None
    else:
        model = OperaSpinorFenwickTree(
            vocab_size=vocab, d=args.d, nb=args.d // 4, num_layers=args.layers,
            pe_mode='none', fold_mode='left', rot_mode='free',
            head_mode='stream', fold_impl='downsweep',
            use_metal=(dev == 'mps'), hmem_nb=args.hmem_nb,
            hmem_decay=args.hmem_decay, hmem_conv=args.hmem_conv,
            hmem_rule=args.hmem_rule, hmem_chunk=args.hmem_chunk,
            hmem_cms=hmem_cms,
            hmem_key_src=args.hmem_key_src, hmem_rank=args.hmem_rank,
            hmem_fg_rank=args.hmem_fg_rank,
            hmem_delta_p=args.hmem_delta_p,
            hmem_delta_beta_max=args.hmem_delta_beta_max,
            node_product=args.node_product, stream_conv=args.stream_conv,
            trim_fusion_gate=args.trim_fusion_gate,
            tie=args.tie, resid_mode=args.resid, hmem_chain=args.hmem_chain,
            resid_init_scale=('auto' if args.resid == 'add' else None)).to(dev)
        mu, ad = split_muon_params(model, ('fusion_gate',))
        probe = None
        if args.mid_probe:
            probe = torch.nn.Linear(model.head.in_features if hasattr(model, 'head')
                                    and hasattr(model.head, 'in_features') else args.d,
                                    vocab).to(dev)
        opt = Muon([{'params': [q for _, q in mu], 'names': [n for n, _ in mu],
                     'use_muon': True, 'lr': 0.02, 'weight_decay': 0.01},
                    {'params': [q for _, q in ad] + (list(probe.parameters()) if probe else []),
                     'use_muon': False, 'lr': 1e-3}],
                   lr=1e-3)
    n_params = sum(q.numel() for q in model.parameters())
    base_lr = [grp['lr'] for grp in opt.param_groups]
    g = torch.Generator().manual_seed(args.seed + 1)
    warm = 200
    t0 = time.time()
    print(f"[{args.tag}] arch={args.arch} d={args.d} L={args.layers} params={n_params:,} "
          f"hmem={args.hmem_nb} decay={args.hmem_decay} conv={args.hmem_conv} "
          f"nprod={args.node_product} sconv={args.stream_conv} trimfg={args.trim_fusion_gate} "
          f"T={args.T} pairs={args.pairs} vocab={vocab} steps={args.steps} "
          f"hops={args.hops} target={args.target}", flush=True)
    for step in range(args.steps):
        f = (step + 1) / warm if step < warm else \
            0.5 * (1 + math.cos(math.pi * (step - warm) / (args.steps - warm)))
        for grp, lr0 in zip(opt.param_groups, base_lr):
            grp['lr'] = lr0 * f
        N = args.pairs[step % len(args.pairs)]
        ids, qm, _, *mid = make_batch(args.batch, args.T, N, g, dev, args.hops,
                                      args.target, with_mid=args.mid_aux > 0)
        lens = torch.full((args.batch,), args.T, device=dev)
        with torch.autocast(dev if dev != 'cpu' else 'cpu', dtype=torch.bfloat16,
                            enabled=(dev != 'cpu')):
            out = _forward_logits(model, ids, lens,
                                  head_last_only=args.mid_aux <= 0,
                                  return_states=probe is not None)
            if isinstance(out, list):
                all_logits = out
                logits = out[-1]
                mid_logits = out[0]
            else:
                all_logits = out.logits
                logits = all_logits[-1]
                mid_logits = (probe(out.states[0].float()) if probe is not None
                              else all_logits[0])
        tgt = (torch.roll(ids, 1, dims=1) if args.control
               else torch.roll(ids, -1, dims=1))
        loss = F.cross_entropy(logits.float()[qm], tgt[qm])
        if args.mid_aux > 0:
            mid_loss = F.cross_entropy(mid_logits.float()[qm], mid[0][qm])
            loss = loss + args.mid_aux * mid_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == args.steps - 1:
            extra = (f"(layer-1 mid loss {mid_loss.item():.3f})  "
                     if args.mid_aux > 0 else '')
            print(f"  step {step:5d}  query loss {loss.item():.3f}  {extra}"
                  f"({time.time() - t0:.0f}s)", flush=True)
    res = {'tag': args.tag, 'arch': args.arch, 'params': n_params,
           'd': args.d, 'layers': args.layers, 'T': args.T,
           'hmem_nb': args.hmem_nb, 'hmem_decay': args.hmem_decay,
           'hmem_conv': args.hmem_conv, 'hmem_rule': args.hmem_rule,
           'hmem_chunk': args.hmem_chunk,
           'hmem_cms': (list(map(list, hmem_cms)) if hmem_cms else None),
           'hmem_key_src': args.hmem_key_src, 'hmem_rank': args.hmem_rank,
           'hmem_fg_rank': args.hmem_fg_rank,
           'hmem_delta_p': args.hmem_delta_p,
           'hmem_delta_beta_max': args.hmem_delta_beta_max,
           'node_product': args.node_product, 'stream_conv': args.stream_conv,
           'trim_fusion_gate': args.trim_fusion_gate,
           'hops': args.hops,
           'target': args.target, 'seed': args.seed,
           'tie': args.tie, 'resid': args.resid, 'mid_aux': args.mid_aux, 'mid_probe': args.mid_probe, 'hmem_chain': args.hmem_chain,
           'steps': args.steps, 'results': {}}
    print("\n  accuracy at query positions (chance 1/512; 'knows the value set' ~1/N):")
    for N in args.pairs:
        acc, bd = evaluate(model, args.T, N, dev, control=args.control,
                           hops=args.hops, target=args.target)
        res['results'][N] = {'acc': acc, 'by_distance': bd, 'one_over_N': 1 / N}
        print(f"  N={N:3d}  acc {acc:.3f}   (1/N = {1 / N:.3f})   by key->query distance: "
              + " ".join(f"[{k},...):{v:.2f}" for k, v in bd.items()), flush=True)
    if args.diag and args.hops == 2 and args.arch == 'opera':
        res['key_diag'] = {N: key_diagnostic(model, args.T, N, dev)
                           for N in (4, 16)}
    if args.save:
        torch.save(model.state_dict(), args.save)
    out = os.path.join(ROOT, 'runs_reprs', f'mqar_{args.tag}.json')
    json.dump(res, open(out, 'w'), indent=2)
    print(f"  wrote {out}")


if __name__ == '__main__':
    main()
