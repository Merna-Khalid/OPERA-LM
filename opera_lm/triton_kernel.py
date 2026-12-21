"""
Fused Triton kernel for OPERA's compose node -- a CUDA port of
metal_kernel.py's V2 kernel (`fused_node`): rotate both children +
geometric product + gated combine + output rotation, all in one kernel
launch (forward), with a matching backward kernel that recomputes those
intermediates from the saved inputs instead of loading them. Also ports
the V3 fused activation (`fused_act`, tanh(x) + 0.1x).

This file does not re-derive the compose node's math: it transliterates
the already-verified MSL kernel in metal_kernel.py (NODE_FWD/NODE_BWD)
line-for-line into Triton, and reuses metal_kernel.py's own einsum-based
reference implementations (_node_fwd_reference / _node_bwd_reference) as
both the CPU/no-CUDA fallback and the correctness oracle below -- so the
risk surface here is "did the transliteration preserve the math," not
"is the math right" (that was already settled by metal_kernel.py's own
test suite).

Strategy credit: Truong, M. H., Hirst, E. (2026), "Versor: A Geometric
Sequence Architecture Enhanced Scale Generalization and Interpretability
via Conformal Algebra" (arXiv:2602.10195), report a 78x kernel speedup
for their Clifford-algebra sequence model from custom Triton/MLX kernels
that exploit the algebra's FIXED, sparse basis-multiplication table
(bit-masked basis contraction) instead of a dense GEMM per geometric
product. OPERA's compose node has the same shape of opportunity: `gs`/
`gv` below are a small fixed bilinear form (7 multiplies + a cross
product per block, not a general matmul), which is exactly why the
eager path's dense-GEMM block-rotation trick (`_dense_rot`/M_L/M_R in
model.py) is memory-hungry relative to the actual arithmetic intensity
-- materializing an [nb*3, nb*3]-shaped dense rotation matrix to do a
handful of FMAs per block is the mismatch this kernel removes, mirroring
Versor's bit-masked-contraction fix for the same underlying mismatch.

Requirements: a CUDA device and `triton` installed. Falls back to pure
PyTorch (identical math, delegated to metal_kernel.py's own reference
functions) everywhere else -- the fallback is also the reference for the
correctness tests below.

Run the test suite ON YOUR GPU MACHINE before training with it:
    python3 -m opera_lm.triton_kernel --test
It checks (1) the fallback reproduces metal_kernel.py's own verified
reference math, (2) analytic backward matches autograd, and -- if a CUDA
GPU + triton are available -- (3) the Triton kernel's forward/backward
match the fallback bitwise-tolerably, including a non-orthogonal R_O case
(rot_mode='free').
NOTE: written and initially math-verified WITHOUT a CUDA GPU (ported
mechanically from the already-hardware-verified Metal kernel rather than
re-derived); the Triton execution path itself has since passed --test on
a Kaggle T4 (2026-08-20): forward err 1.4e-6, backward err 3.8e-6, and
1.9e-6/7.6e-6 for the non-orthogonal-R_O (rot_mode='free') case. Still
unmeasured: actual wall-clock speedup vs the eager/_dense_rot path --
this test only checks correctness, not that it's faster. Re-run --test
after any change to this file, and on any GPU family you haven't
verified against yet (fp16/bf16 tolerances in particular are untested).
"""
import torch
import torch.nn.functional as F

from .metal_kernel import (_node_fwd_reference, _node_bwd_reference,
                           _fwd_reference)
from .hmem_kernel import gdelta_reference

try:
    import triton
    import triton.language as tl
    _TRITON_IMPORT_ERROR = None
except ImportError as e:                              # pragma: no cover
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR = e


def triton_available():
    return triton is not None and torch.cuda.is_available()


DEFAULT_BLOCK_SIZE = 256


if triton is not None:

    @triton.jit
    def _node_fwd_kernel(
        h_l_ptr, h_r_ptr, RL_ptr, RR_ptr, RO_ptr, g_ptr, out_ptr,
        total, nb,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = t < total
        n = t // nb
        b = t % nb
        base = t * 4
        rb = b * 9

        sl = tl.load(h_l_ptr + base + 0, mask=mask, other=0.0)
        vlx = tl.load(h_l_ptr + base + 1, mask=mask, other=0.0)
        vly = tl.load(h_l_ptr + base + 2, mask=mask, other=0.0)
        vlz = tl.load(h_l_ptr + base + 3, mask=mask, other=0.0)
        sr = tl.load(h_r_ptr + base + 0, mask=mask, other=0.0)
        vrx = tl.load(h_r_ptr + base + 1, mask=mask, other=0.0)
        vry = tl.load(h_r_ptr + base + 2, mask=mask, other=0.0)
        vrz = tl.load(h_r_ptr + base + 3, mask=mask, other=0.0)

        RL0 = tl.load(RL_ptr + rb + 0, mask=mask, other=0.0)
        RL1 = tl.load(RL_ptr + rb + 1, mask=mask, other=0.0)
        RL2 = tl.load(RL_ptr + rb + 2, mask=mask, other=0.0)
        RL3 = tl.load(RL_ptr + rb + 3, mask=mask, other=0.0)
        RL4 = tl.load(RL_ptr + rb + 4, mask=mask, other=0.0)
        RL5 = tl.load(RL_ptr + rb + 5, mask=mask, other=0.0)
        RL6 = tl.load(RL_ptr + rb + 6, mask=mask, other=0.0)
        RL7 = tl.load(RL_ptr + rb + 7, mask=mask, other=0.0)
        RL8 = tl.load(RL_ptr + rb + 8, mask=mask, other=0.0)
        RR0 = tl.load(RR_ptr + rb + 0, mask=mask, other=0.0)
        RR1 = tl.load(RR_ptr + rb + 1, mask=mask, other=0.0)
        RR2 = tl.load(RR_ptr + rb + 2, mask=mask, other=0.0)
        RR3 = tl.load(RR_ptr + rb + 3, mask=mask, other=0.0)
        RR4 = tl.load(RR_ptr + rb + 4, mask=mask, other=0.0)
        RR5 = tl.load(RR_ptr + rb + 5, mask=mask, other=0.0)
        RR6 = tl.load(RR_ptr + rb + 6, mask=mask, other=0.0)
        RR7 = tl.load(RR_ptr + rb + 7, mask=mask, other=0.0)
        RR8 = tl.load(RR_ptr + rb + 8, mask=mask, other=0.0)

        v0x = RL0 * vlx + RL1 * vly + RL2 * vlz
        v0y = RL3 * vlx + RL4 * vly + RL5 * vlz
        v0z = RL6 * vlx + RL7 * vly + RL8 * vlz
        v1x = RR0 * vrx + RR1 * vry + RR2 * vrz
        v1y = RR3 * vrx + RR4 * vry + RR5 * vrz
        v1z = RR6 * vrx + RR7 * vry + RR8 * vrz

        gs = sl * sr - (v0x * v1x + v0y * v1y + v0z * v1z)
        gvx = sl * v1x + sr * v0x + (v0y * v1z - v0z * v1y)
        gvy = sl * v1y + sr * v0y + (v0z * v1x - v0x * v1z)
        gvz = sl * v1z + sr * v0z + (v0x * v1y - v0y * v1x)

        g0 = tl.load(g_ptr + (n * 3 + 0) * nb + b, mask=mask, other=0.0)
        g1 = tl.load(g_ptr + (n * 3 + 1) * nb + b, mask=mask, other=0.0)
        g2 = tl.load(g_ptr + (n * 3 + 2) * nb + b, mask=mask, other=0.0)

        fs = g0 * sl + g1 * sr + g2 * gs
        fvx = g0 * v0x + g1 * v1x + g2 * gvx
        fvy = g0 * v0y + g1 * v1y + g2 * gvy
        fvz = g0 * v0z + g1 * v1z + g2 * gvz

        RO0 = tl.load(RO_ptr + rb + 0, mask=mask, other=0.0)
        RO1 = tl.load(RO_ptr + rb + 1, mask=mask, other=0.0)
        RO2 = tl.load(RO_ptr + rb + 2, mask=mask, other=0.0)
        RO3 = tl.load(RO_ptr + rb + 3, mask=mask, other=0.0)
        RO4 = tl.load(RO_ptr + rb + 4, mask=mask, other=0.0)
        RO5 = tl.load(RO_ptr + rb + 5, mask=mask, other=0.0)
        RO6 = tl.load(RO_ptr + rb + 6, mask=mask, other=0.0)
        RO7 = tl.load(RO_ptr + rb + 7, mask=mask, other=0.0)
        RO8 = tl.load(RO_ptr + rb + 8, mask=mask, other=0.0)

        ovx = RO0 * fvx + RO1 * fvy + RO2 * fvz
        ovy = RO3 * fvx + RO4 * fvy + RO5 * fvz
        ovz = RO6 * fvx + RO7 * fvy + RO8 * fvz

        tl.store(out_ptr + base + 0, fs, mask=mask)
        tl.store(out_ptr + base + 1, ovx, mask=mask)
        tl.store(out_ptr + base + 2, ovy, mask=mask)
        tl.store(out_ptr + base + 3, ovz, mask=mask)

    @triton.jit
    def _node_bwd_kernel(
        h_l_ptr, h_r_ptr, RL_ptr, RR_ptr, RO_ptr, g_ptr, gout_ptr,
        dh_l_ptr, dh_r_ptr, dg_ptr, dv0_ptr, dv1_ptr, fv_ptr,
        total, nb,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = t < total
        n = t // nb
        b = t % nb
        base = t * 4
        b3 = t * 3
        rb = b * 9

        sl = tl.load(h_l_ptr + base + 0, mask=mask, other=0.0)
        vlx = tl.load(h_l_ptr + base + 1, mask=mask, other=0.0)
        vly = tl.load(h_l_ptr + base + 2, mask=mask, other=0.0)
        vlz = tl.load(h_l_ptr + base + 3, mask=mask, other=0.0)
        sr = tl.load(h_r_ptr + base + 0, mask=mask, other=0.0)
        vrx = tl.load(h_r_ptr + base + 1, mask=mask, other=0.0)
        vry = tl.load(h_r_ptr + base + 2, mask=mask, other=0.0)
        vrz = tl.load(h_r_ptr + base + 3, mask=mask, other=0.0)

        RL0 = tl.load(RL_ptr + rb + 0, mask=mask, other=0.0)
        RL1 = tl.load(RL_ptr + rb + 1, mask=mask, other=0.0)
        RL2 = tl.load(RL_ptr + rb + 2, mask=mask, other=0.0)
        RL3 = tl.load(RL_ptr + rb + 3, mask=mask, other=0.0)
        RL4 = tl.load(RL_ptr + rb + 4, mask=mask, other=0.0)
        RL5 = tl.load(RL_ptr + rb + 5, mask=mask, other=0.0)
        RL6 = tl.load(RL_ptr + rb + 6, mask=mask, other=0.0)
        RL7 = tl.load(RL_ptr + rb + 7, mask=mask, other=0.0)
        RL8 = tl.load(RL_ptr + rb + 8, mask=mask, other=0.0)
        RR0 = tl.load(RR_ptr + rb + 0, mask=mask, other=0.0)
        RR1 = tl.load(RR_ptr + rb + 1, mask=mask, other=0.0)
        RR2 = tl.load(RR_ptr + rb + 2, mask=mask, other=0.0)
        RR3 = tl.load(RR_ptr + rb + 3, mask=mask, other=0.0)
        RR4 = tl.load(RR_ptr + rb + 4, mask=mask, other=0.0)
        RR5 = tl.load(RR_ptr + rb + 5, mask=mask, other=0.0)
        RR6 = tl.load(RR_ptr + rb + 6, mask=mask, other=0.0)
        RR7 = tl.load(RR_ptr + rb + 7, mask=mask, other=0.0)
        RR8 = tl.load(RR_ptr + rb + 8, mask=mask, other=0.0)
        RO0 = tl.load(RO_ptr + rb + 0, mask=mask, other=0.0)
        RO1 = tl.load(RO_ptr + rb + 1, mask=mask, other=0.0)
        RO2 = tl.load(RO_ptr + rb + 2, mask=mask, other=0.0)
        RO3 = tl.load(RO_ptr + rb + 3, mask=mask, other=0.0)
        RO4 = tl.load(RO_ptr + rb + 4, mask=mask, other=0.0)
        RO5 = tl.load(RO_ptr + rb + 5, mask=mask, other=0.0)
        RO6 = tl.load(RO_ptr + rb + 6, mask=mask, other=0.0)
        RO7 = tl.load(RO_ptr + rb + 7, mask=mask, other=0.0)
        RO8 = tl.load(RO_ptr + rb + 8, mask=mask, other=0.0)

        # recompute v0, v1, gs, gv, fv -- nothing was saved
        v0x = RL0 * vlx + RL1 * vly + RL2 * vlz
        v0y = RL3 * vlx + RL4 * vly + RL5 * vlz
        v0z = RL6 * vlx + RL7 * vly + RL8 * vlz
        v1x = RR0 * vrx + RR1 * vry + RR2 * vrz
        v1y = RR3 * vrx + RR4 * vry + RR5 * vrz
        v1z = RR6 * vrx + RR7 * vry + RR8 * vrz
        gs = sl * sr - (v0x * v1x + v0y * v1y + v0z * v1z)
        gvx = sl * v1x + sr * v0x + (v0y * v1z - v0z * v1y)
        gvy = sl * v1y + sr * v0y + (v0z * v1x - v0x * v1z)
        gvz = sl * v1z + sr * v0z + (v0x * v1y - v0y * v1x)

        g0 = tl.load(g_ptr + (n * 3 + 0) * nb + b, mask=mask, other=0.0)
        g1 = tl.load(g_ptr + (n * 3 + 1) * nb + b, mask=mask, other=0.0)
        g2 = tl.load(g_ptr + (n * 3 + 2) * nb + b, mask=mask, other=0.0)
        fvx = g0 * v0x + g1 * v1x + g2 * gvx
        fvy = g0 * v0y + g1 * v1y + g2 * gvy
        fvz = g0 * v0z + g1 * v1z + g2 * gvz

        ds_out = tl.load(gout_ptr + base + 0, mask=mask, other=0.0)
        dovx = tl.load(gout_ptr + base + 1, mask=mask, other=0.0)
        dovy = tl.load(gout_ptr + base + 2, mask=mask, other=0.0)
        dovz = tl.load(gout_ptr + base + 3, mask=mask, other=0.0)
        # dfv = R_O^T @ dov
        dfvx = RO0 * dovx + RO3 * dovy + RO6 * dovz
        dfvy = RO1 * dovx + RO4 * dovy + RO7 * dovz
        dfvz = RO2 * dovx + RO5 * dovy + RO8 * dovz

        dg0 = ds_out * sl + (dfvx * v0x + dfvy * v0y + dfvz * v0z)
        dg1 = ds_out * sr + (dfvx * v1x + dfvy * v1y + dfvz * v1z)
        dg2 = ds_out * gs + (dfvx * gvx + dfvy * gvy + dfvz * gvz)
        dgs = g2 * ds_out
        dgvx = g2 * dfvx
        dgvy = g2 * dfvy
        dgvz = g2 * dfvz

        dsl = g0 * ds_out + dgs * sr + (dgvx * v1x + dgvy * v1y + dgvz * v1z)
        dsr = g1 * ds_out + dgs * sl + (dgvx * v0x + dgvy * v0y + dgvz * v0z)
        dv0x = g0 * dfvx + sr * dgvx + (v1y * dgvz - v1z * dgvy) - dgs * v1x
        dv0y = g0 * dfvy + sr * dgvy + (v1z * dgvx - v1x * dgvz) - dgs * v1y
        dv0z = g0 * dfvz + sr * dgvz + (v1x * dgvy - v1y * dgvx) - dgs * v1z
        dv1x = g1 * dfvx + sl * dgvx + (dgvy * v0z - dgvz * v0y) - dgs * v0x
        dv1y = g1 * dfvy + sl * dgvy + (dgvz * v0x - dgvx * v0z) - dgs * v0y
        dv1z = g1 * dfvz + sl * dgvz + (dgvx * v0y - dgvy * v0x) - dgs * v0z

        # rotate gradients back: dv_l = R_L^T dv0 ; dv_r = R_R^T dv1
        dvlx = RL0 * dv0x + RL3 * dv0y + RL6 * dv0z
        dvly = RL1 * dv0x + RL4 * dv0y + RL7 * dv0z
        dvlz = RL2 * dv0x + RL5 * dv0y + RL8 * dv0z
        dvrx = RR0 * dv1x + RR3 * dv1y + RR6 * dv1z
        dvry = RR1 * dv1x + RR4 * dv1y + RR7 * dv1z
        dvrz = RR2 * dv1x + RR5 * dv1y + RR8 * dv1z

        tl.store(dh_l_ptr + base + 0, dsl, mask=mask)
        tl.store(dh_l_ptr + base + 1, dvlx, mask=mask)
        tl.store(dh_l_ptr + base + 2, dvly, mask=mask)
        tl.store(dh_l_ptr + base + 3, dvlz, mask=mask)
        tl.store(dh_r_ptr + base + 0, dsr, mask=mask)
        tl.store(dh_r_ptr + base + 1, dvrx, mask=mask)
        tl.store(dh_r_ptr + base + 2, dvry, mask=mask)
        tl.store(dh_r_ptr + base + 3, dvrz, mask=mask)
        tl.store(dg_ptr + (n * 3 + 0) * nb + b, dg0, mask=mask)
        tl.store(dg_ptr + (n * 3 + 1) * nb + b, dg1, mask=mask)
        tl.store(dg_ptr + (n * 3 + 2) * nb + b, dg2, mask=mask)
        tl.store(dv0_ptr + b3 + 0, dv0x, mask=mask)
        tl.store(dv0_ptr + b3 + 1, dv0y, mask=mask)
        tl.store(dv0_ptr + b3 + 2, dv0z, mask=mask)
        tl.store(dv1_ptr + b3 + 0, dv1x, mask=mask)
        tl.store(dv1_ptr + b3 + 1, dv1y, mask=mask)
        tl.store(dv1_ptr + b3 + 2, dv1z, mask=mask)
        tl.store(fv_ptr + b3 + 0, fvx, mask=mask)
        tl.store(fv_ptr + b3 + 1, fvy, mask=mask)
        tl.store(fv_ptr + b3 + 2, fvz, mask=mask)

    @triton.jit
    def _act_fwd_kernel(x_ptr, y_ptr, total, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # Overflow-safe tanh. The naive (e-1)/(e+1) with e = exp(2x)
        # overflows fp32 to inf for x > ~44.4, making th = inf/inf = nan
        # in the FORWARD -- observed as non-finite losses only at d >=
        # 2048, where sqrt(d) (the worst-case LayerNorm output feeding
        # this activation, before the affine gain) first crosses that
        # threshold (Recall research 8e/8f: one nan at d2048 step 29224,
        # an escalating rate at d3072; d <= 1536 cannot reach it). With
        # z = exp(-2|x|) in (0, 1] the form below is exact for every
        # representable x, on every triton version (no tl.tanh needed).
        z = tl.exp(-2.0 * tl.abs(x))
        th = tl.where(x >= 0, (1.0 - z) / (1.0 + z), (z - 1.0) / (1.0 + z))
        tl.store(y_ptr + offs, th + 0.1 * x, mask=mask)

    @triton.jit
    def _act_bwd_kernel(x_ptr, gy_ptr, gx_ptr, total, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        gy = tl.load(gy_ptr + offs, mask=mask, other=0.0)
        # Overflow-safe sech^2: 1 - tanh(x)^2 == 4z/(1+z)^2 with
        # z = exp(-2|x|) -- same value, no exp overflow and no 1-th^2
        # cancellation at large |x| (see _act_fwd_kernel).
        z = tl.exp(-2.0 * tl.abs(x))
        den = (1.0 + z) * (1.0 + z)
        tl.store(gx_ptr + offs, gy * (4.0 * z / den + 0.1),
                 mask=mask)

    @triton.jit
    def _gdelta_fwd_kernel(
        K_ptr, V_ptr, A_ptr, BT_ptr, R_ptr, Sck_ptr,
        T, H, nck,
        P: tl.constexpr, KDA: tl.constexpr, CKPT: tl.constexpr = 16,
    ):
        """Row/block-parallel selective-erase Gated Delta-Rule forward pass.
        One program per (b, h) holds S [P, P] in registers across T steps and
        writes checkpoints Sck every CKPT=16 steps."""
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        offs_p = tl.arange(0, P)
        offs_pp = offs_p[:, None] * P + offs_p[None, :]

        S = tl.zeros([P, P], dtype=tl.float32)
        kp = tl.zeros([P], dtype=tl.float32)

        for ck in range(nck):
            base_ck = ((b * nck + ck) * H + h) * (P * P)
            tl.store(Sck_ptr + base_ck + offs_pp, S)
            t0 = ck * CKPT
            t1 = tl.minimum(T, t0 + CKPT)
            for t in range(t0, t1):
                bth = (b * T + t) * H + h
                base_p = bth * P
                vt = tl.load(V_ptr + base_p + offs_p)
                kt = tl.load(K_ptr + base_p + offs_p)
                bet = tl.load(BT_ptr + bth)
                if KDA:
                    ac = tl.load(A_ptr + base_p + offs_p)
                    Sd = S * ac[None, :]
                else:
                    at = tl.load(A_ptr + bth)
                    Sd = S * at
                vh = tl.sum(Sd * kp[None, :], axis=1)
                be = bet * (vt - vh)
                S = Sd + be[:, None] * kp[None, :]
                rt = tl.sum(S * kt[None, :], axis=1)
                tl.store(R_ptr + base_p + offs_p, rt)
                kp = kt

    @triton.jit
    def _gdelta_bwd_kernel(
        K_ptr, V_ptr, A_ptr, BT_ptr, Sck_ptr, G_ptr, Sbuf_ptr,
        DK_ptr, DV_ptr, DA_ptr, DBT_ptr,
        T, H, nck,
        P: tl.constexpr, KDA: tl.constexpr, CKPT: tl.constexpr = 16,
    ):
        """Chunked-16 checkpointed reverse-time adjoint for Gated Delta-Rule."""
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        offs_p = tl.arange(0, P)
        offs_pp = offs_p[:, None] * P + offs_p[None, :]

        G = tl.zeros([P, P], dtype=tl.float32)
        dk_next = tl.zeros([P], dtype=tl.float32)

        for ck_rev in range(nck):
            ck = nck - 1 - ck_rev
            t0 = ck * CKPT
            t1 = tl.minimum(T, t0 + CKPT)
            cnt = t1 - t0

            base_ck = ((b * nck + ck) * H + h) * (P * P)
            S = tl.load(Sck_ptr + base_ck + offs_pp)
            prev0 = tl.maximum(t0 - 1, 0)
            kp0 = tl.load(K_ptr + ((b * T + prev0) * H + h) * P + offs_p)
            kp = tl.where(t0 > 0, kp0, 0.0)

            for slot in range(cnt):
                t = t0 + slot
                sb_row = (pid * CKPT + slot) * (P * P)
                tl.store(Sbuf_ptr + sb_row + offs_pp, S)
                bth = (b * T + t) * H + h
                base_p = bth * P
                vt = tl.load(V_ptr + base_p + offs_p)
                kt = tl.load(K_ptr + base_p + offs_p)
                bet = tl.load(BT_ptr + bth)
                if KDA:
                    ac = tl.load(A_ptr + base_p + offs_p)
                    Sd = S * ac[None, :]
                else:
                    at = tl.load(A_ptr + bth)
                    Sd = S * at
                vh = tl.sum(Sd * kp[None, :], axis=1)
                be = bet * (vt - vh)
                S = Sd + be[:, None] * kp[None, :]
                kp = kt

            for rev in range(cnt):
                slot = cnt - 1 - rev
                t = t0 + slot
                sb_row = (pid * CKPT + slot) * (P * P)
                Sprev = tl.load(Sbuf_ptr + sb_row + offs_pp)
                bth = (b * T + t) * H + h
                base_p = bth * P

                vt = tl.load(V_ptr + base_p + offs_p)
                kt = tl.load(K_ptr + base_p + offs_p)
                gt = tl.load(G_ptr + base_p + offs_p)
                bet = tl.load(BT_ptr + bth)
                prev_t = tl.maximum(t - 1, 0)
                pt_ld = tl.load(K_ptr + ((b * T + prev_t) * H + h) * P + offs_p)
                pt = tl.where(t > 0, pt_ld, 0.0)

                if KDA:
                    ac = tl.load(A_ptr + base_p + offs_p)
                    Sd = Sprev * ac[None, :]
                else:
                    at = tl.load(A_ptr + bth)
                    Sd = Sprev * at

                vh = tl.sum(Sd * pt[None, :], axis=1)
                er = vt - vh
                be = bet * er
                St = Sd + be[:, None] * pt[None, :]

                G = G + gt[:, None] * kt[None, :]
                dk_t = tl.sum(St * gt[:, None], axis=0) + dk_next
                tl.store(DK_ptr + base_p + offs_p, dk_t)

                u = tl.sum(G * pt[None, :], axis=1)
                tl.store(DV_ptr + base_p + offs_p, bet * u)
                tl.store(DBT_ptr + bth, tl.sum(u * er, axis=0))

                bu = bet * u
                dk_next = tl.sum(G * be[:, None] - Sd * bu[:, None], axis=0)
                G_mod = G - bu[:, None] * pt[None, :]
                if KDA:
                    da_vec = tl.sum(G_mod * Sprev, axis=0)
                    tl.store(DA_ptr + base_p + offs_p, da_vec)
                    G = G_mod * ac[None, :]
                else:
                    da_sc = tl.sum(tl.sum(G_mod * Sprev, axis=1), axis=0)
                    tl.store(DA_ptr + bth, da_sc)
                    G = G_mod * at


class FusedNodeTriton(torch.autograd.Function):
    """Same contract as metal_kernel.FusedNode: saves only the six
    inputs, backward recomputes everything else from them."""

    @staticmethod
    def forward(ctx, h_l, h_r, R_L, R_R, R_O, g):
        if g.dtype != h_l.dtype:
            g = g.to(h_l.dtype)
        if triton_available() and h_l.device.type == 'cuda':
            N, nb, _ = h_l.shape
            h_lc = h_l.contiguous().float()
            h_rc = h_r.contiguous().float()
            Rl = R_L.reshape(nb, 9).float().contiguous()
            Rr = R_R.reshape(nb, 9).float().contiguous()
            Ro = R_O.reshape(nb, 9).float().contiguous()
            gc = g.contiguous().float()
            out = torch.empty_like(h_lc)
            total = N * nb
            grid = (triton.cdiv(total, DEFAULT_BLOCK_SIZE),)
            _node_fwd_kernel[grid](h_lc, h_rc, Rl, Rr, Ro, gc, out,
                                   total, nb, BLOCK_SIZE=DEFAULT_BLOCK_SIZE)
            out = out.to(h_l.dtype)
        else:
            out = _node_fwd_reference(h_l, h_r, R_L, R_R, R_O, g)
        ctx.save_for_backward(h_l, h_r, R_L, R_R, R_O, g)
        return out

    @staticmethod
    def backward(ctx, gout):
        h_l, h_r, R_L, R_R, R_O, g = ctx.saved_tensors
        if triton_available() and h_l.device.type == 'cuda':
            N, nb, _ = h_l.shape
            h_lc = h_l.contiguous().float()
            h_rc = h_r.contiguous().float()
            Rl = R_L.reshape(nb, 9).float().contiguous()
            Rr = R_R.reshape(nb, 9).float().contiguous()
            Ro = R_O.reshape(nb, 9).float().contiguous()
            gc = g.contiguous().float()
            goutc = gout.contiguous().to(h_l.dtype).float()
            dh_l = torch.empty_like(h_lc)
            dh_r = torch.empty_like(h_rc)
            dg = torch.empty_like(gc)
            dv0 = torch.empty(N, nb, 3, device=h_l.device, dtype=torch.float32)
            dv1 = torch.empty(N, nb, 3, device=h_l.device, dtype=torch.float32)
            fv = torch.empty(N, nb, 3, device=h_l.device, dtype=torch.float32)
            total = N * nb
            grid = (triton.cdiv(total, DEFAULT_BLOCK_SIZE),)
            _node_bwd_kernel[grid](h_lc, h_rc, Rl, Rr, Ro, gc, goutc,
                                   dh_l, dh_r, dg, dv0, dv1, fv,
                                   total, nb, BLOCK_SIZE=DEFAULT_BLOCK_SIZE)
            dh_l = dh_l.to(h_l.dtype)
            dh_r = dh_r.to(h_r.dtype)
            dg = dg.to(g.dtype)
            # Same reasoning as metal_kernel.FusedNode.backward: dv0/dv1/fv
            # come free from the kernel's in-register recompute, so dR_L/
            # dR_R/dR_O reduce to a plain einsum over N here rather than
            # an R_O^{-1}-based recovery (which would require R_O
            # orthogonal, i.e. rot_mode='so3' only -- this path supports
            # rot_mode='free' too).
            dR_L = torch.einsum('nki,nkj->kij', dv0, h_l[..., 1:].float())
            dR_R = torch.einsum('nki,nkj->kij', dv1, h_r[..., 1:].float())
            dR_O = torch.einsum('nki,nkj->kij', gout[..., 1:].float(), fv)
            return dh_l, dh_r, dR_L, dR_R, dR_O, dg
        return _node_bwd_reference(h_l, h_r, R_L, R_R, R_O, g, gout)


class FusedActTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        if triton_available() and x.device.type == 'cuda':
            xc = x.contiguous().float()
            y = torch.empty_like(xc)
            total = x.numel()
            grid = (triton.cdiv(total, DEFAULT_BLOCK_SIZE),)
            _act_fwd_kernel[grid](xc, y, total, BLOCK_SIZE=DEFAULT_BLOCK_SIZE)
            return y.to(x.dtype)
        return torch.tanh(x) + 0.1 * x

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        if triton_available() and x.device.type == 'cuda':
            xc = x.contiguous().float()
            gyc = gy.contiguous().to(x.dtype).float()
            gx = torch.empty_like(xc)
            total = x.numel()
            grid = (triton.cdiv(total, DEFAULT_BLOCK_SIZE),)
            _act_bwd_kernel[grid](xc, gyc, gx, total, BLOCK_SIZE=DEFAULT_BLOCK_SIZE)
            return gx.to(x.dtype)
        th = torch.tanh(x)
        return gy * (1.0 - th * th + 0.1)


def _gdelta_fwd_cpu(k, v, a, bt, ckpt=16):
    """Chunked-16 checkpointed forward pass in pure PyTorch (CPU/fallback &
    test oracle for the Triton GDelta kernel)."""
    B, T, H, P = k.shape
    kda = (a.dim() == 4)
    nck = max(1, (T + ckpt - 1) // ckpt)
    r = torch.empty_like(k)
    Sck = torch.empty(B, nck, H, P, P, device=k.device, dtype=k.dtype)
    S = k.new_zeros(B, H, P, P)
    kp = k.new_zeros(B, H, P)
    for t in range(T):
        if (t % ckpt) == 0:
            Sck[:, t // ckpt] = S
        kt, vt, at, bet = k[:, t], v[:, t], a[:, t], bt[:, t]
        Sd = (at[:, :, None, :] if kda else at[:, :, None, None]) * S
        vh = torch.einsum('bhij,bhj->bhi', Sd, kp)
        S = Sd + (bet[..., None] * (vt - vh)).unsqueeze(-1) * kp.unsqueeze(-2)
        r[:, t] = torch.einsum('bhij,bhj->bhi', S, kt)
        kp = kt
    return r, Sck


def _gdelta_bwd_cpu(k, v, a, bt, Sck, gr, ckpt=16):
    """Chunked-16 checkpointed analytic reverse-time backward in pure PyTorch."""
    B, T, H, P = k.shape
    kda = (a.dim() == 4)
    nck = Sck.shape[1]
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    da = torch.empty_like(a)
    dbt = torch.empty_like(bt)
    G = k.new_zeros(B, H, P, P)
    dk_next = k.new_zeros(B, H, P)

    for ck in range(nck - 1, -1, -1):
        t0 = ck * ckpt
        t1 = min(T, t0 + ckpt)
        if t0 >= t1:
            continue
        S = Sck[:, ck].clone()
        kp = k[:, t0 - 1] if t0 > 0 else k.new_zeros(B, H, P)
        Sbuf = []
        for t in range(t0, t1):
            Sbuf.append(S)
            kt, vt, at, bet = k[:, t], v[:, t], a[:, t], bt[:, t]
            Sd = (at[:, :, None, :] if kda else at[:, :, None, None]) * S
            vh = torch.einsum('bhij,bhj->bhi', Sd, kp)
            S = Sd + (bet[..., None] * (vt - vh)).unsqueeze(-1) * kp.unsqueeze(-2)
            kp = kt

        for t in range(t1 - 1, t0 - 1, -1):
            Sprev = Sbuf[t - t0]
            kt, vt, at, bet, gt = k[:, t], v[:, t], a[:, t], bt[:, t], gr[:, t]
            pt = k[:, t - 1] if t > 0 else k.new_zeros(B, H, P)
            ac = at[:, :, None, :] if kda else at[:, :, None, None]
            Sd = ac * Sprev
            vh = torch.einsum('bhij,bhj->bhi', Sd, pt)
            er = vt - vh
            be = bet[..., None] * er
            St = Sd + be.unsqueeze(-1) * pt.unsqueeze(-2)

            G = G + gt.unsqueeze(-1) * kt.unsqueeze(-2)
            dk[:, t] = torch.einsum('bhij,bhi->bhj', St, gt) + dk_next
            u = torch.einsum('bhij,bhj->bhi', G, pt)
            dv[:, t] = bet[..., None] * u
            dbt[:, t] = (u * er).sum(dim=-1)

            bu = bet[..., None] * u
            dk_next = (torch.einsum('bhij,bhi->bhj', G, be)
                       - torch.einsum('bhij,bhi->bhj', Sd, bu))
            G_mod = G - bu.unsqueeze(-1) * pt.unsqueeze(-2)
            if kda:
                da[:, t] = (G_mod * Sprev).sum(dim=-2)
                G = G_mod * at[:, :, None, :]
            else:
                da[:, t] = (G_mod * Sprev).sum(dim=(-2, -1))
                G = G_mod * at[:, :, None, None]
    return dk, dv, da, dbt


def _gdelta_fwd_impl(k, v, a, bt):
    B, T, H, P = k.shape
    kda = int(a.dim() == 4)
    nck = max(1, (T + 15) // 16)
    if triton_available() and k.is_cuda:
        r = torch.empty_like(k)
        Sck = torch.empty(B, nck, H, P, P, device=k.device, dtype=torch.float32)
        if T > 0:
            _gdelta_fwd_kernel[(B * H,)](
                k, v, a, bt, r, Sck, T, H, nck,
                P=P, KDA=kda, num_warps=(2 if P >= 32 else 1))
        return r, Sck
    return _gdelta_fwd_cpu(k, v, a, bt)


def _gdelta_bwd_impl(k, v, a, bt, Sck, gr):
    B, T, H, P = k.shape
    kda = int(a.dim() == 4)
    nck = Sck.shape[1]
    if triton_available() and k.is_cuda:
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        da = torch.empty_like(a)
        dbt = torch.empty_like(bt)
        if T > 0:
            Sbuf = torch.empty(B * H, 16, P * P, device=k.device, dtype=torch.float32)
            _gdelta_bwd_kernel[(B * H,)](
                k, v, a, bt, Sck, gr, Sbuf,
                dk, dv, da, dbt, T, H, nck,
                P=P, KDA=kda, num_warps=(2 if P >= 32 else 1))
        return dk, dv, da, dbt
    return _gdelta_bwd_cpu(k, v, a, bt, Sck, gr)


# ===========================================================================
# Flash-OPERA (v3.1) Kernels:
#   1. gdelta_triton_v3: 3-stage split-grid parallel chunk-32 WY pipeline
#      (F1: prep T_inv/W/Y @ (B*H, nck) -> F2: tiny state scan @ (B*H,) ->
#       F3: output R @ (B*H, nck); backward B1: dS scan @ (B*H,) ->
#       B2: intra-chunk grads @ (B*H, nck)). Zero Sbuf HBM traffic, halved
#      Sck checkpoints (CKPT=32), native bf16/fp16/fp32 k/v, optional bf16
#      W/U buffers under autocast/bf16.
#   2. fused_node_norm_act(_pair)_triton_v3: Chunked-row register-accumulated
#      fused sigmoid gate + rot_free node combine (trim_fusion_gate) +
#      LayerNorm/RMSNorm/BlockRMS + overflow-safe tanh(z) + 0.1z over native
#      fp32/bf16/fp16 strided inputs (eliminates 6 [N, nb, 3/4] intermediates).
# ===========================================================================
GDELTA_V3_CHUNK = 32

if triton is not None:

    @triton.jit
    def _gdelta_v3_prep_fwd_kernel(
        K_ptr, V_ptr, A_ptr, BT_ptr,
        W_ptr, Y_ptr, glast_ptr, Glast_ptr,
        T, H, nck,
        P: tl.constexpr, P_PAD: tl.constexpr,
        PREC: tl.constexpr, CHUNK: tl.constexpr = 32,
    ):
        pid_bh = tl.program_id(0)
        ck = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        t0 = ck * CHUNK

        offs_c = tl.arange(0, CHUNK)
        offs_p = tl.arange(0, P_PAD)
        mask_p = offs_p < P
        strict_low = (offs_c[:, None] > offs_c[None, :]).to(tl.float32)
        causal_low = (offs_c[:, None] >= offs_c[None, :])

        ts = t0 + offs_c
        val_c = ts < T
        ts_safe = tl.minimum(ts, T - 1)
        prev_ts = ts - 1
        val_prev = val_c & (prev_ts >= 0)
        prev_safe = tl.maximum(prev_ts, 0)

        bth_q = (b * T + ts_safe) * H + h
        bth_p = (b * T + prev_safe) * H + h
        mask_cp = val_c[:, None] & mask_p[None, :]
        mask_pp = val_prev[:, None] & mask_p[None, :]

        V_c = tl.load(V_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
        P_c = tl.load(K_ptr + bth_p[:, None] * P + offs_p[None, :], mask=mask_pp, other=0.0).to(tl.float32)
        a_c = tl.load(A_ptr + bth_q, mask=val_c, other=1.0).to(tl.float32)
        b_c = tl.load(BT_ptr + bth_q, mask=val_c, other=0.0).to(tl.float32)

        iz_f = tl.where(a_c <= 1e-30, 1.0, 0.0)
        la = tl.where(a_c <= 1e-30, 0.0, tl.log(tl.maximum(a_c, 1e-30)))
        zc = tl.cumsum(iz_f, axis=0)
        gc = tl.cumsum(la, axis=0)
        gamma = tl.where(zc < 0.5, tl.exp(tl.maximum(gc, -100.0)), 0.0)
        zdiff = tl.abs(zc[:, None] - zc[None, :]) < 0.5
        Gamma = tl.where(causal_low & zdiff, tl.exp(tl.maximum(gc[:, None] - gc[None, :], -100.0)), 0.0)

        PPt = tl.dot(P_c, tl.trans(P_c), input_precision=PREC)
        A_mat = (b_c[:, None] * Gamma * strict_low) * PPt
        T_inv = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)
        for stage in tl.static_range(5):
            m = 1 << stage
            off_mask = ((offs_c[:, None] // (2 * m)) == (offs_c[None, :] // (2 * m))) & ((offs_c[:, None] // m) > (offs_c[None, :] // m))
            A_s = tl.where(off_mask, A_mat, 0.0)
            T_inv = T_inv - tl.dot(tl.dot(T_inv, A_s, input_precision=PREC), T_inv, input_precision=PREC)

        W_c = tl.dot(T_inv, (b_c * gamma)[:, None] * P_c, input_precision=PREC)
        Y_c = tl.dot(T_inv, b_c[:, None] * V_c, input_precision=PREC)

        gamma_last = tl.sum(tl.where(offs_c == CHUNK - 1, gamma, 0.0), axis=0)
        Gamma_last = tl.sum(tl.where(offs_c[:, None] == CHUNK - 1, Gamma, 0.0), axis=0)

        tl.store(W_ptr + bth_q[:, None] * P + offs_p[None, :], W_c.to(W_ptr.dtype.element_ty), mask=mask_cp)
        tl.store(Y_ptr + bth_q[:, None] * P + offs_p[None, :], Y_c.to(Y_ptr.dtype.element_ty), mask=mask_cp)
        tl.store(glast_ptr + (b * nck + ck) * H + h, gamma_last)
        tl.store(Glast_ptr + bth_q, Gamma_last, mask=val_c)

    @triton.jit
    def _gdelta_v3_state_fwd_kernel(
        K_ptr, W_ptr, YU_ptr, glast_ptr, Glast_ptr, Sck_ptr,
        T, H, nck,
        P: tl.constexpr, P_PAD: tl.constexpr,
        PREC: tl.constexpr, CHUNK: tl.constexpr = 32,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        offs_c = tl.arange(0, CHUNK)
        offs_p = tl.arange(0, P_PAD)
        mask_p = offs_p < P

        S0 = tl.zeros([P_PAD, P_PAD], dtype=tl.float32)

        for ck in range(nck):
            base_ck = ((b * nck + ck) * H + h) * (P * P)
            tl.store(
                Sck_ptr + base_ck + offs_p[:, None] * P + offs_p[None, :],
                S0,
                mask=mask_p[:, None] & mask_p[None, :],
            )
            t0 = ck * CHUNK
            ts = t0 + offs_c
            val_c = ts < T
            ts_safe = tl.minimum(ts, T - 1)
            prev_ts = ts - 1
            val_prev = val_c & (prev_ts >= 0)
            prev_safe = tl.maximum(prev_ts, 0)

            bth_q = (b * T + ts_safe) * H + h
            bth_p = (b * T + prev_safe) * H + h
            mask_cp = val_c[:, None] & mask_p[None, :]
            mask_pp = val_prev[:, None] & mask_p[None, :]

            W_c = tl.load(W_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
            Y_c = tl.load(YU_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
            P_c = tl.load(K_ptr + bth_p[:, None] * P + offs_p[None, :], mask=mask_pp, other=0.0).to(tl.float32)
            gamma_last = tl.load(glast_ptr + (b * nck + ck) * H + h).to(tl.float32)
            Gamma_last = tl.load(Glast_ptr + bth_q, mask=val_c, other=0.0).to(tl.float32)

            U_c = Y_c - tl.dot(W_c, tl.trans(S0), input_precision=PREC)
            tl.store(YU_ptr + bth_q[:, None] * P + offs_p[None, :], U_c.to(YU_ptr.dtype.element_ty), mask=mask_cp)
            S0 = gamma_last * S0 + tl.dot(tl.trans(U_c), Gamma_last[:, None] * P_c, input_precision=PREC)

    @triton.jit
    def _gdelta_v3_out_fwd_kernel(
        K_ptr, A_ptr, U_ptr, Sck_ptr, R_ptr,
        T, H, nck,
        P: tl.constexpr, P_PAD: tl.constexpr,
        PREC: tl.constexpr, CHUNK: tl.constexpr = 32,
    ):
        pid_bh = tl.program_id(0)
        ck = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        t0 = ck * CHUNK

        offs_c = tl.arange(0, CHUNK)
        offs_p = tl.arange(0, P_PAD)
        mask_p = offs_p < P
        causal_low = (offs_c[:, None] >= offs_c[None, :])
        causal_f = causal_low.to(tl.float32)

        base_ck = ((b * nck + ck) * H + h) * (P * P)
        S0 = tl.load(
            Sck_ptr + base_ck + offs_p[:, None] * P + offs_p[None, :],
            mask=mask_p[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)

        ts = t0 + offs_c
        val_c = ts < T
        ts_safe = tl.minimum(ts, T - 1)
        prev_ts = ts - 1
        val_prev = val_c & (prev_ts >= 0)
        prev_safe = tl.maximum(prev_ts, 0)

        bth_q = (b * T + ts_safe) * H + h
        bth_p = (b * T + prev_safe) * H + h
        mask_cp = val_c[:, None] & mask_p[None, :]
        mask_pp = val_prev[:, None] & mask_p[None, :]

        Q_c = tl.load(K_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
        P_c = tl.load(K_ptr + bth_p[:, None] * P + offs_p[None, :], mask=mask_pp, other=0.0).to(tl.float32)
        U_c = tl.load(U_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
        a_c = tl.load(A_ptr + bth_q, mask=val_c, other=1.0).to(tl.float32)

        iz_f = tl.where(a_c <= 1e-30, 1.0, 0.0)
        la = tl.where(a_c <= 1e-30, 0.0, tl.log(tl.maximum(a_c, 1e-30)))
        zc = tl.cumsum(iz_f, axis=0)
        gc = tl.cumsum(la, axis=0)
        gamma = tl.where(zc < 0.5, tl.exp(tl.maximum(gc, -100.0)), 0.0)
        zdiff = tl.abs(zc[:, None] - zc[None, :]) < 0.5
        Gamma = tl.where(causal_low & zdiff, tl.exp(tl.maximum(gc[:, None] - gc[None, :], -100.0)), 0.0)

        M_causal = (Gamma * causal_f) * tl.dot(Q_c, tl.trans(P_c), input_precision=PREC)
        R_c = gamma[:, None] * tl.dot(Q_c, tl.trans(S0), input_precision=PREC) + tl.dot(M_causal, U_c, input_precision=PREC)
        tl.store(R_ptr + bth_q[:, None] * P + offs_p[None, :], R_c, mask=mask_cp)

    @triton.jit
    def _gdelta_v3_bwd_ds_kernel(
        K_ptr, A_ptr, W_ptr, G_ptr, dSck_ptr,
        T, H, nck,
        P: tl.constexpr, P_PAD: tl.constexpr,
        PREC: tl.constexpr, CHUNK: tl.constexpr = 32,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        offs_c = tl.arange(0, CHUNK)
        offs_p = tl.arange(0, P_PAD)
        mask_p = offs_p < P
        causal_low = (offs_c[:, None] >= offs_c[None, :])
        causal_f = causal_low.to(tl.float32)

        dS_next = tl.zeros([P_PAD, P_PAD], dtype=tl.float32)

        for ck_rev in range(nck):
            ck = nck - 1 - ck_rev
            base_ck = ((b * nck + ck) * H + h) * (P * P)
            tl.store(
                dSck_ptr + base_ck + offs_p[:, None] * P + offs_p[None, :],
                dS_next,
                mask=mask_p[:, None] & mask_p[None, :],
            )
            t0 = ck * CHUNK
            ts = t0 + offs_c
            val_c = ts < T
            ts_safe = tl.minimum(ts, T - 1)
            prev_ts = ts - 1
            val_prev = val_c & (prev_ts >= 0)
            prev_safe = tl.maximum(prev_ts, 0)

            bth_q = (b * T + ts_safe) * H + h
            bth_p = (b * T + prev_safe) * H + h
            mask_cp = val_c[:, None] & mask_p[None, :]
            mask_pp = val_prev[:, None] & mask_p[None, :]

            Q_c = tl.load(K_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
            P_c = tl.load(K_ptr + bth_p[:, None] * P + offs_p[None, :], mask=mask_pp, other=0.0).to(tl.float32)
            W_c = tl.load(W_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
            dR_c = tl.load(G_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
            a_c = tl.load(A_ptr + bth_q, mask=val_c, other=1.0).to(tl.float32)

            iz_f = tl.where(a_c <= 1e-30, 1.0, 0.0)
            la = tl.where(a_c <= 1e-30, 0.0, tl.log(tl.maximum(a_c, 1e-30)))
            zc = tl.cumsum(iz_f, axis=0)
            gc = tl.cumsum(la, axis=0)
            gamma = tl.where(zc < 0.5, tl.exp(tl.maximum(gc, -100.0)), 0.0)
            Gamma = tl.where(causal_low & (tl.abs(zc[:, None] - zc[None, :]) < 0.5),
                             tl.exp(tl.maximum(gc[:, None] - gc[None, :], -100.0)), 0.0)
            gamma_last = tl.sum(tl.where(offs_c == CHUNK - 1, gamma, 0.0), axis=0)
            Gamma_last = tl.sum(tl.where(offs_c[:, None] == CHUNK - 1, Gamma, 0.0), axis=0)

            M_causal = (Gamma * causal_f) * tl.dot(Q_c, tl.trans(P_c), input_precision=PREC)
            Q_eff = gamma[:, None] * Q_c - tl.dot(M_causal, W_c, input_precision=PREC)
            dS_p = tl.dot(dS_next, tl.trans(Gamma_last[:, None] * P_c), input_precision=PREC)
            dS_next = (gamma_last * dS_next
                       - tl.dot(dS_p, W_c, input_precision=PREC)
                       + tl.dot(tl.trans(dR_c), Q_eff, input_precision=PREC))

    @triton.jit
    def _gdelta_v3_bwd_intra_kernel(
        K_ptr, V_ptr, A_ptr, BT_ptr, Sck_ptr, dSck_ptr, U_ptr, G_ptr,
        DK_ptr, DV_ptr, DA_ptr, DBT_ptr, dP0_ptr,
        T, H, nck,
        P: tl.constexpr, P_PAD: tl.constexpr,
        PREC: tl.constexpr, CHUNK: tl.constexpr = 32,
    ):
        pid_bh = tl.program_id(0)
        ck = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        t0 = ck * CHUNK

        offs_c = tl.arange(0, CHUNK)
        offs_p = tl.arange(0, P_PAD)
        mask_p = offs_p < P
        strict_low_b = (offs_c[:, None] > offs_c[None, :])
        strict_low = strict_low_b.to(tl.float32)
        causal_low = (offs_c[:, None] >= offs_c[None, :])
        causal_f = causal_low.to(tl.float32)
        S_up = (offs_c[:, None] + 1 == offs_c[None, :]).to(tl.float32)

        ts = t0 + offs_c
        val_c = ts < T
        ts_safe = tl.minimum(ts, T - 1)
        prev_ts = ts - 1
        val_prev = val_c & (prev_ts >= 0)
        prev_safe = tl.maximum(prev_ts, 0)

        base_ck = ((b * nck + ck) * H + h) * (P * P)
        S0 = tl.load(
            Sck_ptr + base_ck + offs_p[:, None] * P + offs_p[None, :],
            mask=mask_p[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dS_next = tl.load(
            dSck_ptr + base_ck + offs_p[:, None] * P + offs_p[None, :],
            mask=mask_p[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)

        bth_q = (b * T + ts_safe) * H + h
        bth_p = (b * T + prev_safe) * H + h
        mask_cp = val_c[:, None] & mask_p[None, :]
        mask_pp = val_prev[:, None] & mask_p[None, :]

        Q_c = tl.load(K_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
        V_c = tl.load(V_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
        U_c = tl.load(U_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
        dR_c = tl.load(G_ptr + bth_q[:, None] * P + offs_p[None, :], mask=mask_cp, other=0.0).to(tl.float32)
        P_c = tl.load(K_ptr + bth_p[:, None] * P + offs_p[None, :], mask=mask_pp, other=0.0).to(tl.float32)
        a_c = tl.load(A_ptr + bth_q, mask=val_c, other=1.0).to(tl.float32)
        b_c = tl.load(BT_ptr + bth_q, mask=val_c, other=0.0).to(tl.float32)

        iz_f = tl.where(a_c <= 1e-30, 1.0, 0.0)
        la = tl.where(a_c <= 1e-30, 0.0, tl.log(tl.maximum(a_c, 1e-30)))
        zc = tl.cumsum(iz_f, axis=0)
        gc = tl.cumsum(la, axis=0)
        zp = zc - iz_f
        gp = gc - la

        gamma = tl.where(zc < 0.5, tl.exp(tl.maximum(gc, -100.0)), 0.0)
        gamma_prev = tl.where(zp < 0.5, tl.exp(tl.maximum(gp, -100.0)), 0.0)
        Gamma = tl.where(causal_low & (tl.abs(zc[:, None] - zc[None, :]) < 0.5),
                         tl.exp(tl.maximum(gc[:, None] - gc[None, :], -100.0)), 0.0)
        Gamma_prev = tl.where(strict_low_b & (tl.abs(zp[:, None] - zc[None, :]) < 0.5),
                              tl.exp(tl.maximum(gp[:, None] - gc[None, :], -100.0)), 0.0)

        PPt = tl.dot(P_c, tl.trans(P_c), input_precision=PREC)
        QPt = tl.dot(Q_c, tl.trans(P_c), input_precision=PREC)
        A_mat = (b_c[:, None] * Gamma * strict_low) * PPt
        T_inv = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)
        for stage in tl.static_range(5):
            m = 1 << stage
            off_mask = ((offs_c[:, None] // (2 * m)) == (offs_c[None, :] // (2 * m))) & ((offs_c[:, None] // m) > (offs_c[None, :] // m))
            A_s = tl.where(off_mask, A_mat, 0.0)
            T_inv = T_inv - tl.dot(tl.dot(T_inv, A_s, input_precision=PREC), T_inv, input_precision=PREC)

        M_causal = (Gamma * causal_f) * QPt
        Gamma_last = tl.sum(tl.where(offs_c[:, None] == CHUNK - 1, Gamma, 0.0), axis=0)
        P_end = Gamma_last[:, None] * P_c

        dU = tl.dot(tl.trans(M_causal), dR_c, input_precision=PREC) + tl.dot(P_end, tl.trans(dS_next), input_precision=PREC)
        Z = tl.dot(tl.trans(T_inv), dU, input_precision=PREC)
        dV_c = b_c[:, None] * Z
        dM = tl.dot(dR_c, tl.trans(U_c), input_precision=PREC) * causal_f
        dA = -tl.dot(Z, tl.trans(U_c), input_precision=PREC) * strict_low
        B0 = tl.dot(P_c, tl.trans(S0), input_precision=PREC)
        Q0 = tl.dot(Q_c, tl.trans(S0), input_precision=PREC)

        dbt_c = tl.sum(Z * (V_c - gamma[:, None] * B0), axis=1) + tl.sum(dA * Gamma * PPt, axis=1)
        dQ_c = tl.dot(gamma[:, None] * dR_c, S0, input_precision=PREC) + tl.dot(dM * Gamma, P_c, input_precision=PREC)
        UdS = tl.dot(U_c, dS_next, input_precision=PREC)
        dA_sym = dA * (b_c[:, None] * Gamma)
        dP_c = (Gamma_last[:, None] * UdS
                - tl.dot((b_c * gamma)[:, None] * Z, S0, input_precision=PREC)
                + tl.dot(tl.trans(dM * Gamma), Q_c, input_precision=PREC)
                + tl.dot(dA_sym + tl.trans(dA_sym), P_c, input_precision=PREC))

        dk_c = dQ_c + tl.dot(S_up, dP_c, input_precision="ieee")
        dP0_row = tl.sum(tl.where(offs_c[:, None] == 0, dP_c, 0.0), axis=0)

        dgamma = tl.sum(dR_c * Q0, axis=1) - b_c * tl.sum(Z * B0, axis=1)
        dgamma = dgamma + tl.where(offs_c == CHUNK - 1, tl.sum(tl.sum(dS_next * S0, axis=1), axis=0), 0.0)
        dGamma = (dM * QPt + dA * (b_c[:, None] * PPt)
                  + tl.where(offs_c[:, None] == CHUNK - 1, tl.sum(UdS * P_c, axis=1)[None, :], 0.0)) * strict_low
        da_c = gamma_prev * tl.sum(dgamma[:, None] * Gamma, axis=0) + tl.sum(tl.dot(tl.trans(Gamma), dGamma, input_precision=PREC) * Gamma_prev, axis=1)

        tl.store(DV_ptr + bth_q[:, None] * P + offs_p[None, :], dV_c.to(DV_ptr.dtype.element_ty), mask=mask_cp)
        tl.store(DK_ptr + bth_q[:, None] * P + offs_p[None, :], dk_c.to(DK_ptr.dtype.element_ty), mask=mask_cp)
        tl.store(DA_ptr + bth_q, da_c.to(DA_ptr.dtype.element_ty), mask=val_c)
        tl.store(DBT_ptr + bth_q, dbt_c.to(DBT_ptr.dtype.element_ty), mask=val_c)
        tl.store(dP0_ptr + ((b * nck + ck) * H + h) * P + offs_p, dP0_row, mask=mask_p)

    @triton.jit
    def _node_norm_act_v3_fwd_kernel(
        h_l_ptr, h_r_ptr, RL_ptr, RR_ptr, RO_ptr, gl_ptr,
        nw_ptr, nb_ptr, out_ptr,
        stride_hl_n, stride_hr_n, stride_out_n,
        N_rows, nb, eps,
        BLOCK_NB: tl.constexpr, NORM_MODE: tl.constexpr, ACT_ON: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr = 8,
    ):
        tile = tl.program_id(0)
        b = tl.arange(0, BLOCK_NB)
        mask_b = b < nb
        rb = b * 9

        RL0 = tl.load(RL_ptr + rb + 0, mask=mask_b, other=0.0)
        RL1 = tl.load(RL_ptr + rb + 1, mask=mask_b, other=0.0)
        RL2 = tl.load(RL_ptr + rb + 2, mask=mask_b, other=0.0)
        RL3 = tl.load(RL_ptr + rb + 3, mask=mask_b, other=0.0)
        RL4 = tl.load(RL_ptr + rb + 4, mask=mask_b, other=0.0)
        RL5 = tl.load(RL_ptr + rb + 5, mask=mask_b, other=0.0)
        RL6 = tl.load(RL_ptr + rb + 6, mask=mask_b, other=0.0)
        RL7 = tl.load(RL_ptr + rb + 7, mask=mask_b, other=0.0)
        RL8 = tl.load(RL_ptr + rb + 8, mask=mask_b, other=0.0)
        RR0 = tl.load(RR_ptr + rb + 0, mask=mask_b, other=0.0)
        RR1 = tl.load(RR_ptr + rb + 1, mask=mask_b, other=0.0)
        RR2 = tl.load(RR_ptr + rb + 2, mask=mask_b, other=0.0)
        RR3 = tl.load(RR_ptr + rb + 3, mask=mask_b, other=0.0)
        RR4 = tl.load(RR_ptr + rb + 4, mask=mask_b, other=0.0)
        RR5 = tl.load(RR_ptr + rb + 5, mask=mask_b, other=0.0)
        RR6 = tl.load(RR_ptr + rb + 6, mask=mask_b, other=0.0)
        RR7 = tl.load(RR_ptr + rb + 7, mask=mask_b, other=0.0)
        RR8 = tl.load(RR_ptr + rb + 8, mask=mask_b, other=0.0)
        RO0 = tl.load(RO_ptr + rb + 0, mask=mask_b, other=0.0)
        RO1 = tl.load(RO_ptr + rb + 1, mask=mask_b, other=0.0)
        RO2 = tl.load(RO_ptr + rb + 2, mask=mask_b, other=0.0)
        RO3 = tl.load(RO_ptr + rb + 3, mask=mask_b, other=0.0)
        RO4 = tl.load(RO_ptr + rb + 4, mask=mask_b, other=0.0)
        RO5 = tl.load(RO_ptr + rb + 5, mask=mask_b, other=0.0)
        RO6 = tl.load(RO_ptr + rb + 6, mask=mask_b, other=0.0)
        RO7 = tl.load(RO_ptr + rb + 7, mask=mask_b, other=0.0)
        RO8 = tl.load(RO_ptr + rb + 8, mask=mask_b, other=0.0)

        if NORM_MODE == 0:
            w0 = tl.load(nw_ptr + b * 4 + 0, mask=mask_b, other=1.0).to(tl.float32)
            w1 = tl.load(nw_ptr + b * 4 + 1, mask=mask_b, other=1.0).to(tl.float32)
            w2 = tl.load(nw_ptr + b * 4 + 2, mask=mask_b, other=1.0).to(tl.float32)
            w3 = tl.load(nw_ptr + b * 4 + 3, mask=mask_b, other=1.0).to(tl.float32)
            b0 = tl.load(nb_ptr + b * 4 + 0, mask=mask_b, other=0.0).to(tl.float32)
            b1 = tl.load(nb_ptr + b * 4 + 1, mask=mask_b, other=0.0).to(tl.float32)
            b2 = tl.load(nb_ptr + b * 4 + 2, mask=mask_b, other=0.0).to(tl.float32)
            b3 = tl.load(nb_ptr + b * 4 + 3, mask=mask_b, other=0.0).to(tl.float32)
        else:
            bg = tl.load(nw_ptr + b, mask=mask_b, other=1.0).to(tl.float32)

        invD = 1.0 / (4.0 * nb)
        row_start = tile * ROWS_PER_CTA
        for r_idx in range(ROWS_PER_CTA):
            n = row_start + r_idx
            if n < N_rows:
                in_l = n * stride_hl_n + b * 4
                in_r = n * stride_hr_n + b * 4
                out_o = n * stride_out_n + b * 4

                sl = tl.load(h_l_ptr + in_l + 0, mask=mask_b, other=0.0).to(tl.float32)
                vlx = tl.load(h_l_ptr + in_l + 1, mask=mask_b, other=0.0).to(tl.float32)
                vly = tl.load(h_l_ptr + in_l + 2, mask=mask_b, other=0.0).to(tl.float32)
                vlz = tl.load(h_l_ptr + in_l + 3, mask=mask_b, other=0.0).to(tl.float32)
                sr = tl.load(h_r_ptr + in_r + 0, mask=mask_b, other=0.0).to(tl.float32)
                vrx = tl.load(h_r_ptr + in_r + 1, mask=mask_b, other=0.0).to(tl.float32)
                vry = tl.load(h_r_ptr + in_r + 2, mask=mask_b, other=0.0).to(tl.float32)
                vrz = tl.load(h_r_ptr + in_r + 3, mask=mask_b, other=0.0).to(tl.float32)

                gl0 = tl.load(gl_ptr + (n * 2 + 0) * nb + b, mask=mask_b, other=0.0).to(tl.float32)
                gl1 = tl.load(gl_ptr + (n * 2 + 1) * nb + b, mask=mask_b, other=0.0).to(tl.float32)
                g0 = tl.sigmoid(gl0)
                g1 = tl.sigmoid(gl1)

                v0x = RL0 * vlx + RL1 * vly + RL2 * vlz
                v0y = RL3 * vlx + RL4 * vly + RL5 * vlz
                v0z = RL6 * vlx + RL7 * vly + RL8 * vlz
                v1x = RR0 * vrx + RR1 * vry + RR2 * vrz
                v1y = RR3 * vrx + RR4 * vry + RR5 * vrz
                v1z = RR6 * vrx + RR7 * vry + RR8 * vrz

                fs = tl.where(mask_b, g0 * sl + g1 * sr, 0.0)
                fvx = g0 * v0x + g1 * v1x
                fvy = g0 * v0y + g1 * v1y
                fvz = g0 * v0z + g1 * v1z

                o0 = fs
                o1 = tl.where(mask_b, RO0 * fvx + RO1 * fvy + RO2 * fvz, 0.0)
                o2 = tl.where(mask_b, RO3 * fvx + RO4 * fvy + RO5 * fvz, 0.0)
                o3 = tl.where(mask_b, RO6 * fvx + RO7 * fvy + RO8 * fvz, 0.0)

                if NORM_MODE == 0:
                    mu = tl.sum(o0 + o1 + o2 + o3, axis=0) * invD
                    c0 = tl.where(mask_b, o0 - mu, 0.0)
                    c1 = tl.where(mask_b, o1 - mu, 0.0)
                    c2 = tl.where(mask_b, o2 - mu, 0.0)
                    c3 = tl.where(mask_b, o3 - mu, 0.0)
                    var = tl.sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3, axis=0) * invD
                    inv_std = tl.rsqrt(var + eps)
                    z0 = c0 * inv_std * w0 + b0
                    z1 = c1 * inv_std * w1 + b1
                    z2 = c2 * inv_std * w2 + b2
                    z3 = c3 * inv_std * w3 + b3
                elif NORM_MODE == 1:
                    ms = tl.sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3, axis=0) * invD
                    inv_std = tl.rsqrt(ms + eps)
                    z0 = o0 * inv_std * bg
                    z1 = o1 * inv_std * bg
                    z2 = o2 * inv_std * bg
                    z3 = o3 * inv_std * bg
                else:
                    ms = 0.25 * (o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3)
                    inv_std = tl.rsqrt(ms + eps)
                    z0 = o0 * inv_std * bg
                    z1 = o1 * inv_std * bg
                    z2 = o2 * inv_std * bg
                    z3 = o3 * inv_std * bg

                if ACT_ON == 1:
                    e0 = tl.exp(-2.0 * tl.abs(z0))
                    e1 = tl.exp(-2.0 * tl.abs(z1))
                    e2 = tl.exp(-2.0 * tl.abs(z2))
                    e3 = tl.exp(-2.0 * tl.abs(z3))
                    z0 = tl.where(z0 >= 0, (1.0 - e0) / (1.0 + e0), (e0 - 1.0) / (1.0 + e0)) + 0.1 * z0
                    z1 = tl.where(z1 >= 0, (1.0 - e1) / (1.0 + e1), (e1 - 1.0) / (1.0 + e1)) + 0.1 * z1
                    z2 = tl.where(z2 >= 0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2)) + 0.1 * z2
                    z3 = tl.where(z3 >= 0, (1.0 - e3) / (1.0 + e3), (e3 - 1.0) / (1.0 + e3)) + 0.1 * z3

                tl.store(out_ptr + out_o + 0, z0.to(out_ptr.dtype.element_ty), mask=mask_b)
                tl.store(out_ptr + out_o + 1, z1.to(out_ptr.dtype.element_ty), mask=mask_b)
                tl.store(out_ptr + out_o + 2, z2.to(out_ptr.dtype.element_ty), mask=mask_b)
                tl.store(out_ptr + out_o + 3, z3.to(out_ptr.dtype.element_ty), mask=mask_b)

    @triton.jit
    def _node_norm_act_v3_bwd_kernel(
        h_l_ptr, h_r_ptr, RL_ptr, RR_ptr, RO_ptr, gl_ptr,
        nw_ptr, nb_ptr, gy_ptr,
        dh_l_ptr, dh_r_ptr, dgl_ptr,
        p_dR_ptr, p_dnw_ptr, p_dnb_ptr,
        stride_hl_n, stride_hr_n, stride_gy_n, stride_dhl_n, stride_dhr_n,
        N_rows, nb, eps,
        BLOCK_NB: tl.constexpr, NORM_MODE: tl.constexpr, ACT_ON: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr = 16,
    ):
        tile = tl.program_id(0)
        b = tl.arange(0, BLOCK_NB)
        mask_b = b < nb
        rb = b * 9

        RL0 = tl.load(RL_ptr + rb + 0, mask=mask_b, other=0.0)
        RL1 = tl.load(RL_ptr + rb + 1, mask=mask_b, other=0.0)
        RL2 = tl.load(RL_ptr + rb + 2, mask=mask_b, other=0.0)
        RL3 = tl.load(RL_ptr + rb + 3, mask=mask_b, other=0.0)
        RL4 = tl.load(RL_ptr + rb + 4, mask=mask_b, other=0.0)
        RL5 = tl.load(RL_ptr + rb + 5, mask=mask_b, other=0.0)
        RL6 = tl.load(RL_ptr + rb + 6, mask=mask_b, other=0.0)
        RL7 = tl.load(RL_ptr + rb + 7, mask=mask_b, other=0.0)
        RL8 = tl.load(RL_ptr + rb + 8, mask=mask_b, other=0.0)
        RR0 = tl.load(RR_ptr + rb + 0, mask=mask_b, other=0.0)
        RR1 = tl.load(RR_ptr + rb + 1, mask=mask_b, other=0.0)
        RR2 = tl.load(RR_ptr + rb + 2, mask=mask_b, other=0.0)
        RR3 = tl.load(RR_ptr + rb + 3, mask=mask_b, other=0.0)
        RR4 = tl.load(RR_ptr + rb + 4, mask=mask_b, other=0.0)
        RR5 = tl.load(RR_ptr + rb + 5, mask=mask_b, other=0.0)
        RR6 = tl.load(RR_ptr + rb + 6, mask=mask_b, other=0.0)
        RR7 = tl.load(RR_ptr + rb + 7, mask=mask_b, other=0.0)
        RR8 = tl.load(RR_ptr + rb + 8, mask=mask_b, other=0.0)
        RO0 = tl.load(RO_ptr + rb + 0, mask=mask_b, other=0.0)
        RO1 = tl.load(RO_ptr + rb + 1, mask=mask_b, other=0.0)
        RO2 = tl.load(RO_ptr + rb + 2, mask=mask_b, other=0.0)
        RO3 = tl.load(RO_ptr + rb + 3, mask=mask_b, other=0.0)
        RO4 = tl.load(RO_ptr + rb + 4, mask=mask_b, other=0.0)
        RO5 = tl.load(RO_ptr + rb + 5, mask=mask_b, other=0.0)
        RO6 = tl.load(RO_ptr + rb + 6, mask=mask_b, other=0.0)
        RO7 = tl.load(RO_ptr + rb + 7, mask=mask_b, other=0.0)
        RO8 = tl.load(RO_ptr + rb + 8, mask=mask_b, other=0.0)

        if NORM_MODE == 0:
            w0 = tl.load(nw_ptr + b * 4 + 0, mask=mask_b, other=1.0).to(tl.float32)
            w1 = tl.load(nw_ptr + b * 4 + 1, mask=mask_b, other=1.0).to(tl.float32)
            w2 = tl.load(nw_ptr + b * 4 + 2, mask=mask_b, other=1.0).to(tl.float32)
            w3 = tl.load(nw_ptr + b * 4 + 3, mask=mask_b, other=1.0).to(tl.float32)
            b0 = tl.load(nb_ptr + b * 4 + 0, mask=mask_b, other=0.0).to(tl.float32)
            b1 = tl.load(nb_ptr + b * 4 + 1, mask=mask_b, other=0.0).to(tl.float32)
            b2 = tl.load(nb_ptr + b * 4 + 2, mask=mask_b, other=0.0).to(tl.float32)
            b3 = tl.load(nb_ptr + b * 4 + 3, mask=mask_b, other=0.0).to(tl.float32)
        else:
            bg = tl.load(nw_ptr + b, mask=mask_b, other=1.0).to(tl.float32)

        zeros = tl.zeros([BLOCK_NB], dtype=tl.float32)
        dRL0, dRL1, dRL2 = zeros, zeros, zeros
        dRL3, dRL4, dRL5 = zeros, zeros, zeros
        dRL6, dRL7, dRL8 = zeros, zeros, zeros
        dRR0, dRR1, dRR2 = zeros, zeros, zeros
        dRR3, dRR4, dRR5 = zeros, zeros, zeros
        dRR6, dRR7, dRR8 = zeros, zeros, zeros
        dRO0, dRO1, dRO2 = zeros, zeros, zeros
        dRO3, dRO4, dRO5 = zeros, zeros, zeros
        dRO6, dRO7, dRO8 = zeros, zeros, zeros
        dnw0, dnw1, dnw2, dnw3 = zeros, zeros, zeros, zeros
        dnb0, dnb1, dnb2, dnb3 = zeros, zeros, zeros, zeros

        invD = 1.0 / (4.0 * nb)
        row_start = tile * ROWS_PER_CTA
        for r_idx in range(ROWS_PER_CTA):
            n = row_start + r_idx
            if n < N_rows:
                in_l = n * stride_hl_n + b * 4
                in_r = n * stride_hr_n + b * 4
                out_l = n * stride_dhl_n + b * 4
                out_r = n * stride_dhr_n + b * 4
                gy_o = n * stride_gy_n + b * 4

                sl = tl.load(h_l_ptr + in_l + 0, mask=mask_b, other=0.0).to(tl.float32)
                vlx = tl.load(h_l_ptr + in_l + 1, mask=mask_b, other=0.0).to(tl.float32)
                vly = tl.load(h_l_ptr + in_l + 2, mask=mask_b, other=0.0).to(tl.float32)
                vlz = tl.load(h_l_ptr + in_l + 3, mask=mask_b, other=0.0).to(tl.float32)
                sr = tl.load(h_r_ptr + in_r + 0, mask=mask_b, other=0.0).to(tl.float32)
                vrx = tl.load(h_r_ptr + in_r + 1, mask=mask_b, other=0.0).to(tl.float32)
                vry = tl.load(h_r_ptr + in_r + 2, mask=mask_b, other=0.0).to(tl.float32)
                vrz = tl.load(h_r_ptr + in_r + 3, mask=mask_b, other=0.0).to(tl.float32)

                gl0 = tl.load(gl_ptr + (n * 2 + 0) * nb + b, mask=mask_b, other=0.0).to(tl.float32)
                gl1 = tl.load(gl_ptr + (n * 2 + 1) * nb + b, mask=mask_b, other=0.0).to(tl.float32)
                g0 = tl.sigmoid(gl0)
                g1 = tl.sigmoid(gl1)

                v0x = RL0 * vlx + RL1 * vly + RL2 * vlz
                v0y = RL3 * vlx + RL4 * vly + RL5 * vlz
                v0z = RL6 * vlx + RL7 * vly + RL8 * vlz
                v1x = RR0 * vrx + RR1 * vry + RR2 * vrz
                v1y = RR3 * vrx + RR4 * vry + RR5 * vrz
                v1z = RR6 * vrx + RR7 * vry + RR8 * vrz

                fs = tl.where(mask_b, g0 * sl + g1 * sr, 0.0)
                fvx = g0 * v0x + g1 * v1x
                fvy = g0 * v0y + g1 * v1y
                fvz = g0 * v0z + g1 * v1z

                o0 = fs
                o1 = tl.where(mask_b, RO0 * fvx + RO1 * fvy + RO2 * fvz, 0.0)
                o2 = tl.where(mask_b, RO3 * fvx + RO4 * fvy + RO5 * fvz, 0.0)
                o3 = tl.where(mask_b, RO6 * fvx + RO7 * fvy + RO8 * fvz, 0.0)

                gy0 = tl.load(gy_ptr + gy_o + 0, mask=mask_b, other=0.0).to(tl.float32)
                gy1 = tl.load(gy_ptr + gy_o + 1, mask=mask_b, other=0.0).to(tl.float32)
                gy2 = tl.load(gy_ptr + gy_o + 2, mask=mask_b, other=0.0).to(tl.float32)
                gy3 = tl.load(gy_ptr + gy_o + 3, mask=mask_b, other=0.0).to(tl.float32)

                if NORM_MODE == 0:
                    mu = tl.sum(o0 + o1 + o2 + o3, axis=0) * invD
                    c0 = tl.where(mask_b, o0 - mu, 0.0)
                    c1 = tl.where(mask_b, o1 - mu, 0.0)
                    c2 = tl.where(mask_b, o2 - mu, 0.0)
                    c3 = tl.where(mask_b, o3 - mu, 0.0)
                    var = tl.sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3, axis=0) * invD
                    inv_std = tl.rsqrt(var + eps)
                    xh0, xh1, xh2, xh3 = c0 * inv_std, c1 * inv_std, c2 * inv_std, c3 * inv_std
                    z0 = xh0 * w0 + b0
                    z1 = xh1 * w1 + b1
                    z2 = xh2 * w2 + b2
                    z3 = xh3 * w3 + b3
                    if ACT_ON == 1:
                        e0 = tl.exp(-2.0 * tl.abs(z0))
                        e1 = tl.exp(-2.0 * tl.abs(z1))
                        e2 = tl.exp(-2.0 * tl.abs(z2))
                        e3 = tl.exp(-2.0 * tl.abs(z3))
                        dz0 = gy0 * (4.0 * e0 / ((1.0 + e0) * (1.0 + e0)) + 0.1)
                        dz1 = gy1 * (4.0 * e1 / ((1.0 + e1) * (1.0 + e1)) + 0.1)
                        dz2 = gy2 * (4.0 * e2 / ((1.0 + e2) * (1.0 + e2)) + 0.1)
                        dz3 = gy3 * (4.0 * e3 / ((1.0 + e3) * (1.0 + e3)) + 0.1)
                    else:
                        dz0, dz1, dz2, dz3 = gy0, gy1, gy2, gy3
                    dxh0 = tl.where(mask_b, dz0 * w0, 0.0)
                    dxh1 = tl.where(mask_b, dz1 * w1, 0.0)
                    dxh2 = tl.where(mask_b, dz2 * w2, 0.0)
                    dxh3 = tl.where(mask_b, dz3 * w3, 0.0)
                    s_dxh = tl.sum(dxh0 + dxh1 + dxh2 + dxh3, axis=0)
                    s_dxh_xh = tl.sum(dxh0 * xh0 + dxh1 * xh1 + dxh2 * xh2 + dxh3 * xh3, axis=0)
                    ds_out = (dxh0 - (s_dxh + xh0 * s_dxh_xh) * invD) * inv_std
                    dovx = (dxh1 - (s_dxh + xh1 * s_dxh_xh) * invD) * inv_std
                    dovy = (dxh2 - (s_dxh + xh2 * s_dxh_xh) * invD) * inv_std
                    dovz = (dxh3 - (s_dxh + xh3 * s_dxh_xh) * invD) * inv_std
                    dnw0 += dz0 * xh0
                    dnw1 += dz1 * xh1
                    dnw2 += dz2 * xh2
                    dnw3 += dz3 * xh3
                    dnb0 += dz0
                    dnb1 += dz1
                    dnb2 += dz2
                    dnb3 += dz3
                elif NORM_MODE == 1:
                    ms = tl.sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3, axis=0) * invD
                    inv_std = tl.rsqrt(ms + eps)
                    xh0, xh1, xh2, xh3 = o0 * inv_std, o1 * inv_std, o2 * inv_std, o3 * inv_std
                    z0, z1, z2, z3 = xh0 * bg, xh1 * bg, xh2 * bg, xh3 * bg
                    if ACT_ON == 1:
                        e0 = tl.exp(-2.0 * tl.abs(z0))
                        e1 = tl.exp(-2.0 * tl.abs(z1))
                        e2 = tl.exp(-2.0 * tl.abs(z2))
                        e3 = tl.exp(-2.0 * tl.abs(z3))
                        dz0 = gy0 * (4.0 * e0 / ((1.0 + e0) * (1.0 + e0)) + 0.1)
                        dz1 = gy1 * (4.0 * e1 / ((1.0 + e1) * (1.0 + e1)) + 0.1)
                        dz2 = gy2 * (4.0 * e2 / ((1.0 + e2) * (1.0 + e2)) + 0.1)
                        dz3 = gy3 * (4.0 * e3 / ((1.0 + e3) * (1.0 + e3)) + 0.1)
                    else:
                        dz0, dz1, dz2, dz3 = gy0, gy1, gy2, gy3
                    dxh0 = tl.where(mask_b, dz0 * bg, 0.0)
                    dxh1 = tl.where(mask_b, dz1 * bg, 0.0)
                    dxh2 = tl.where(mask_b, dz2 * bg, 0.0)
                    dxh3 = tl.where(mask_b, dz3 * bg, 0.0)
                    s_dxh_xh = tl.sum(dxh0 * xh0 + dxh1 * xh1 + dxh2 * xh2 + dxh3 * xh3, axis=0)
                    ds_out = (dxh0 - xh0 * (s_dxh_xh * invD)) * inv_std
                    dovx = (dxh1 - xh1 * (s_dxh_xh * invD)) * inv_std
                    dovy = (dxh2 - xh2 * (s_dxh_xh * invD)) * inv_std
                    dovz = (dxh3 - xh3 * (s_dxh_xh * invD)) * inv_std
                    dnw0 += dz0 * xh0 + dz1 * xh1 + dz2 * xh2 + dz3 * xh3
                else:
                    ms = 0.25 * (o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3)
                    inv_std = tl.rsqrt(ms + eps)
                    xh0, xh1, xh2, xh3 = o0 * inv_std, o1 * inv_std, o2 * inv_std, o3 * inv_std
                    z0, z1, z2, z3 = xh0 * bg, xh1 * bg, xh2 * bg, xh3 * bg
                    if ACT_ON == 1:
                        e0 = tl.exp(-2.0 * tl.abs(z0))
                        e1 = tl.exp(-2.0 * tl.abs(z1))
                        e2 = tl.exp(-2.0 * tl.abs(z2))
                        e3 = tl.exp(-2.0 * tl.abs(z3))
                        dz0 = gy0 * (4.0 * e0 / ((1.0 + e0) * (1.0 + e0)) + 0.1)
                        dz1 = gy1 * (4.0 * e1 / ((1.0 + e1) * (1.0 + e1)) + 0.1)
                        dz2 = gy2 * (4.0 * e2 / ((1.0 + e2) * (1.0 + e2)) + 0.1)
                        dz3 = gy3 * (4.0 * e3 / ((1.0 + e3) * (1.0 + e3)) + 0.1)
                    else:
                        dz0, dz1, dz2, dz3 = gy0, gy1, gy2, gy3
                    dxh0, dxh1, dxh2, dxh3 = dz0 * bg, dz1 * bg, dz2 * bg, dz3 * bg
                    s_dxh_xh = 0.25 * (dxh0 * xh0 + dxh1 * xh1 + dxh2 * xh2 + dxh3 * xh3)
                    ds_out = (dxh0 - xh0 * s_dxh_xh) * inv_std
                    dovx = (dxh1 - xh1 * s_dxh_xh) * inv_std
                    dovy = (dxh2 - xh2 * s_dxh_xh) * inv_std
                    dovz = (dxh3 - xh3 * s_dxh_xh) * inv_std
                    dnw0 += dz0 * xh0 + dz1 * xh1 + dz2 * xh2 + dz3 * xh3

                dfvx = RO0 * dovx + RO3 * dovy + RO6 * dovz
                dfvy = RO1 * dovx + RO4 * dovy + RO7 * dovz
                dfvz = RO2 * dovx + RO5 * dovy + RO8 * dovz

                dg0 = ds_out * sl + (dfvx * v0x + dfvy * v0y + dfvz * v0z)
                dg1 = ds_out * sr + (dfvx * v1x + dfvy * v1y + dfvz * v1z)
                dgl0 = dg0 * g0 * (1.0 - g0)
                dgl1 = dg1 * g1 * (1.0 - g1)

                dsl = g0 * ds_out
                dsr = g1 * ds_out
                dv0x, dv0y, dv0z = g0 * dfvx, g0 * dfvy, g0 * dfvz
                dv1x, dv1y, dv1z = g1 * dfvx, g1 * dfvy, g1 * dfvz

                dvlx = RL0 * dv0x + RL3 * dv0y + RL6 * dv0z
                dvly = RL1 * dv0x + RL4 * dv0y + RL7 * dv0z
                dvlz = RL2 * dv0x + RL5 * dv0y + RL8 * dv0z
                dvrx = RR0 * dv1x + RR3 * dv1y + RR6 * dv1z
                dvry = RR1 * dv1x + RR4 * dv1y + RR7 * dv1z
                dvrz = RR2 * dv1x + RR5 * dv1y + RR8 * dv1z

                tl.store(dh_l_ptr + out_l + 0, dsl.to(dh_l_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dh_l_ptr + out_l + 1, dvlx.to(dh_l_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dh_l_ptr + out_l + 2, dvly.to(dh_l_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dh_l_ptr + out_l + 3, dvlz.to(dh_l_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dh_r_ptr + out_r + 0, dsr.to(dh_r_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dh_r_ptr + out_r + 1, dvrx.to(dh_r_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dh_r_ptr + out_r + 2, dvry.to(dh_r_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dh_r_ptr + out_r + 3, dvrz.to(dh_r_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dgl_ptr + (n * 2 + 0) * nb + b, dgl0.to(dgl_ptr.dtype.element_ty), mask=mask_b)
                tl.store(dgl_ptr + (n * 2 + 1) * nb + b, dgl1.to(dgl_ptr.dtype.element_ty), mask=mask_b)

                dRL0 += dv0x * vlx; dRL1 += dv0x * vly; dRL2 += dv0x * vlz
                dRL3 += dv0y * vlx; dRL4 += dv0y * vly; dRL5 += dv0y * vlz
                dRL6 += dv0z * vlx; dRL7 += dv0z * vly; dRL8 += dv0z * vlz
                dRR0 += dv1x * vrx; dRR1 += dv1x * vry; dRR2 += dv1x * vrz
                dRR3 += dv1y * vrx; dRR4 += dv1y * vry; dRR5 += dv1y * vrz
                dRR6 += dv1z * vrx; dRR7 += dv1z * vry; dRR8 += dv1z * vrz
                dRO0 += dovx * fvx; dRO1 += dovx * fvy; dRO2 += dovx * fvz
                dRO3 += dovy * fvx; dRO4 += dovy * fvy; dRO5 += dovy * fvz
                dRO6 += dovz * fvx; dRO7 += dovz * fvy; dRO8 += dovz * fvz

        rbase_l = ((tile * 3 + 0) * nb + b) * 9
        rbase_r = ((tile * 3 + 1) * nb + b) * 9
        rbase_o = ((tile * 3 + 2) * nb + b) * 9
        tl.store(p_dR_ptr + rbase_l + 0, dRL0, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 1, dRL1, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 2, dRL2, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 3, dRL3, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 4, dRL4, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 5, dRL5, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 6, dRL6, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 7, dRL7, mask=mask_b)
        tl.store(p_dR_ptr + rbase_l + 8, dRL8, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 0, dRR0, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 1, dRR1, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 2, dRR2, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 3, dRR3, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 4, dRR4, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 5, dRR5, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 6, dRR6, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 7, dRR7, mask=mask_b)
        tl.store(p_dR_ptr + rbase_r + 8, dRR8, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 0, dRO0, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 1, dRO1, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 2, dRO2, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 3, dRO3, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 4, dRO4, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 5, dRO5, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 6, dRO6, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 7, dRO7, mask=mask_b)
        tl.store(p_dR_ptr + rbase_o + 8, dRO8, mask=mask_b)

        if NORM_MODE == 0:
            wbase = tile * (4 * nb) + b * 4
            tl.store(p_dnw_ptr + wbase + 0, dnw0, mask=mask_b)
            tl.store(p_dnw_ptr + wbase + 1, dnw1, mask=mask_b)
            tl.store(p_dnw_ptr + wbase + 2, dnw2, mask=mask_b)
            tl.store(p_dnw_ptr + wbase + 3, dnw3, mask=mask_b)
            tl.store(p_dnb_ptr + wbase + 0, dnb0, mask=mask_b)
            tl.store(p_dnb_ptr + wbase + 1, dnb1, mask=mask_b)
            tl.store(p_dnb_ptr + wbase + 2, dnb2, mask=mask_b)
            tl.store(p_dnb_ptr + wbase + 3, dnb3, mask=mask_b)
        else:
            tl.store(p_dnw_ptr + tile * nb + b, dnw0, mask=mask_b)


def _gdelta_v3_prec():
    return "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"


def _gdelta_v3_fwd_cpu(k, v, a, bt, bf16_buf=False):
    """3-stage decoupled chunk-32 WY forward pass in pure PyTorch (CPU/fallback oracle)."""
    B, T, H, P = k.shape
    C = GDELTA_V3_CHUNK
    nck = max(1, (T + C - 1) // C)
    buf_dt = torch.bfloat16 if bf16_buf else torch.float32
    k, v, a, bt = k.float(), v.float(), a.float(), bt.float()
    r = torch.empty_like(k)
    Sck = torch.empty(B, nck, H, P, P, device=k.device, dtype=torch.float32)
    W_buf = torch.empty(B, T, H, P, device=k.device, dtype=buf_dt)
    U_buf = torch.empty(B, T, H, P, device=k.device, dtype=buf_dt)
    glast = torch.empty(B, nck, H, device=k.device, dtype=torch.float32)
    Glast = torch.empty(B, T, H, device=k.device, dtype=torch.float32)

    offs = torch.arange(C, device=k.device)
    strict_low = (offs[:, None] > offs[None, :]).to(torch.float32)
    causal_low = (offs[:, None] >= offs[None, :]).to(torch.float32)
    eye_c = torch.eye(C, device=k.device, dtype=torch.float32)

    # F1: per-chunk WY prep
    Y_buf = torch.empty_like(W_buf)
    for ck in range(nck):
        t0 = ck * C
        t1 = min(T, t0 + C)
        clen = t1 - t0
        P_c = k.new_zeros(B, H, C, P)
        V_c = k.new_zeros(B, H, C, P)
        a_c = k.new_ones(B, H, C)
        b_c = k.new_zeros(B, H, C)
        V_c[:, :, :clen] = v[:, t0:t1].permute(0, 2, 1, 3)
        a_c[:, :, :clen] = a[:, t0:t1].permute(0, 2, 1)
        b_c[:, :, :clen] = bt[:, t0:t1].permute(0, 2, 1)
        if t0 > 0:
            P_c[:, :, 0] = k[:, t0 - 1]
        if clen > 1:
            P_c[:, :, 1:clen] = k[:, t0:t1 - 1].permute(0, 2, 1, 3)

        iz = (a_c <= 1e-30).to(torch.int32)
        la = torch.where(iz > 0, torch.zeros_like(a_c), torch.log(a_c.clamp_min(1e-30)))
        zc = iz.cumsum(-1)
        gc = la.cumsum(-1)
        gamma = torch.where(zc == 0, torch.exp(gc.clamp_min(-100.0)), torch.zeros_like(a_c))
        zdiff = (zc[..., :, None] - zc[..., None, :]) == 0
        Gamma = torch.where((causal_low > 0)[None, None] & zdiff,
                            torch.exp((gc[..., :, None] - gc[..., None, :]).clamp_min(-100.0)),
                            torch.zeros_like(causal_low)[None, None])

        PPt = torch.matmul(P_c, P_c.mT)
        A_mat = (b_c[..., None] * Gamma * strict_low[None, None]) * PPt
        T_inv = eye_c.view(1, 1, C, C).expand(B, H, C, C).clone()
        for stage in range(5):
            m = 1 << stage
            om = ((offs[:, None] // (2 * m)) == (offs[None, :] // (2 * m))) & ((offs[:, None] // m) > (offs[None, :] // m))
            A_s = torch.where(om[None, None], A_mat, torch.zeros_like(A_mat))
            T_inv = T_inv - torch.matmul(torch.matmul(T_inv, A_s), T_inv)

        W_c = torch.matmul(T_inv, (b_c * gamma)[..., None] * P_c)
        Y_c = torch.matmul(T_inv, b_c[..., None] * V_c)
        W_buf[:, t0:t1] = W_c[:, :, :clen].permute(0, 2, 1, 3).to(buf_dt)
        Y_buf[:, t0:t1] = Y_c[:, :, :clen].permute(0, 2, 1, 3).to(buf_dt)
        glast[:, ck] = gamma[:, :, -1]
        Glast[:, t0:t1] = Gamma[:, :, -1, :clen].permute(0, 2, 1)

    # F2: tiny inter-chunk state scan
    S0 = k.new_zeros(B, H, P, P)
    for ck in range(nck):
        Sck[:, ck] = S0
        t0 = ck * C
        t1 = min(T, t0 + C)
        clen = t1 - t0
        W_c = k.new_zeros(B, H, C, P)
        Y_c = k.new_zeros(B, H, C, P)
        P_c = k.new_zeros(B, H, C, P)
        G_last = k.new_zeros(B, H, C)
        W_c[:, :, :clen] = W_buf[:, t0:t1].permute(0, 2, 1, 3).float()
        Y_c[:, :, :clen] = Y_buf[:, t0:t1].permute(0, 2, 1, 3).float()
        G_last[:, :, :clen] = Glast[:, t0:t1].permute(0, 2, 1)
        if t0 > 0:
            P_c[:, :, 0] = k[:, t0 - 1]
        if clen > 1:
            P_c[:, :, 1:clen] = k[:, t0:t1 - 1].permute(0, 2, 1, 3)

        U_c = Y_c - torch.matmul(W_c, S0.mT)
        U_buf[:, t0:t1] = U_c[:, :, :clen].permute(0, 2, 1, 3).to(buf_dt)
        S0 = glast[:, ck, :, None, None] * S0 + torch.matmul(U_c.mT, G_last[..., None] * P_c)

    # F3: parallel per-chunk readout
    for ck in range(nck):
        t0 = ck * C
        t1 = min(T, t0 + C)
        clen = t1 - t0
        S0 = Sck[:, ck]
        Q_c = k.new_zeros(B, H, C, P)
        P_c = k.new_zeros(B, H, C, P)
        U_c = k.new_zeros(B, H, C, P)
        a_c = k.new_ones(B, H, C)
        Q_c[:, :, :clen] = k[:, t0:t1].permute(0, 2, 1, 3)
        U_c[:, :, :clen] = U_buf[:, t0:t1].permute(0, 2, 1, 3).float()
        a_c[:, :, :clen] = a[:, t0:t1].permute(0, 2, 1)
        if t0 > 0:
            P_c[:, :, 0] = k[:, t0 - 1]
        if clen > 1:
            P_c[:, :, 1:clen] = k[:, t0:t1 - 1].permute(0, 2, 1, 3)

        iz = (a_c <= 1e-30).to(torch.int32)
        la = torch.where(iz > 0, torch.zeros_like(a_c), torch.log(a_c.clamp_min(1e-30)))
        zc = iz.cumsum(-1)
        gc = la.cumsum(-1)
        gamma = torch.where(zc == 0, torch.exp(gc.clamp_min(-100.0)), torch.zeros_like(a_c))
        zdiff = (zc[..., :, None] - zc[..., None, :]) == 0
        Gamma = torch.where((causal_low > 0)[None, None] & zdiff,
                            torch.exp((gc[..., :, None] - gc[..., None, :]).clamp_min(-100.0)),
                            torch.zeros_like(causal_low)[None, None])
        M_causal = (Gamma * causal_low[None, None]) * torch.matmul(Q_c, P_c.mT)
        R_c = gamma[..., None] * torch.matmul(Q_c, S0.mT) + torch.matmul(M_causal, U_c)
        r[:, t0:t1] = R_c[:, :, :clen].permute(0, 2, 1, 3)
    return r, Sck, W_buf, U_buf


def _gdelta_v3_bwd_cpu(k, v, a, bt, Sck, W_buf, U_buf, gr):
    """Decoupled B1+B2 chunk-32 WY backward pass in pure PyTorch (CPU/fallback oracle)."""
    B, T, H, P = k.shape
    C = GDELTA_V3_CHUNK
    nck = Sck.shape[1]
    k_dt, v_dt, a_dt, bt_dt = k.dtype, v.dtype, a.dtype, bt.dtype
    k, v, a, bt, gr = k.float(), v.float(), a.float(), bt.float(), gr.float()
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    da = torch.empty_like(a)
    dbt = torch.empty_like(bt)
    dSck = torch.empty(B, nck, H, P, P, device=k.device, dtype=torch.float32)
    dP0 = torch.empty(B, nck, H, P, device=k.device, dtype=torch.float32)

    offs = torch.arange(C, device=k.device)
    strict_low_b = offs[:, None] > offs[None, :]
    strict_low = strict_low_b.to(torch.float32)
    causal_low = (offs[:, None] >= offs[None, :]).to(torch.float32)
    S_up = (offs[:, None] + 1 == offs[None, :]).to(torch.float32)
    eye_c = torch.eye(C, device=k.device, dtype=torch.float32)

    # B1: decoupled dS scan (zero T_inv)
    dS_next = k.new_zeros(B, H, P, P)
    for ck in range(nck - 1, -1, -1):
        dSck[:, ck] = dS_next
        t0 = ck * C
        t1 = min(T, t0 + C)
        clen = t1 - t0
        Q_c = k.new_zeros(B, H, C, P)
        P_c = k.new_zeros(B, H, C, P)
        W_c = k.new_zeros(B, H, C, P)
        dR_c = k.new_zeros(B, H, C, P)
        a_c = k.new_ones(B, H, C)
        Q_c[:, :, :clen] = k[:, t0:t1].permute(0, 2, 1, 3)
        W_c[:, :, :clen] = W_buf[:, t0:t1].permute(0, 2, 1, 3).float()
        dR_c[:, :, :clen] = gr[:, t0:t1].permute(0, 2, 1, 3)
        a_c[:, :, :clen] = a[:, t0:t1].permute(0, 2, 1)
        if t0 > 0:
            P_c[:, :, 0] = k[:, t0 - 1]
        if clen > 1:
            P_c[:, :, 1:clen] = k[:, t0:t1 - 1].permute(0, 2, 1, 3)

        iz = (a_c <= 1e-30).to(torch.int32)
        la = torch.where(iz > 0, torch.zeros_like(a_c), torch.log(a_c.clamp_min(1e-30)))
        zc = iz.cumsum(-1)
        gc = la.cumsum(-1)
        gamma = torch.where(zc == 0, torch.exp(gc.clamp_min(-100.0)), torch.zeros_like(a_c))
        Gamma = torch.where((causal_low > 0)[None, None] & ((zc[..., :, None] - zc[..., None, :]) == 0),
                            torch.exp((gc[..., :, None] - gc[..., None, :]).clamp_min(-100.0)),
                            torch.zeros_like(causal_low)[None, None])
        M_causal = (Gamma * causal_low[None, None]) * torch.matmul(Q_c, P_c.mT)
        Q_eff = gamma[..., None] * Q_c - torch.matmul(M_causal, W_c)
        dS_p = torch.matmul(dS_next, (Gamma[:, :, -1, :, None] * P_c).mT)
        dS_next = (gamma[:, :, -1, None, None] * dS_next
                   - torch.matmul(dS_p, W_c)
                   + torch.matmul(dR_c.mT, Q_eff))

    # B2: independent per-chunk intra-chunk gradients
    for ck in range(nck):
        t0 = ck * C
        t1 = min(T, t0 + C)
        clen = t1 - t0
        S0 = Sck[:, ck].float()
        dS_n = dSck[:, ck].float()
        Q_c = k.new_zeros(B, H, C, P)
        P_c = k.new_zeros(B, H, C, P)
        V_c = k.new_zeros(B, H, C, P)
        U_c = k.new_zeros(B, H, C, P)
        dR_c = k.new_zeros(B, H, C, P)
        a_c = k.new_ones(B, H, C)
        b_c = k.new_zeros(B, H, C)

        Q_c[:, :, :clen] = k[:, t0:t1].permute(0, 2, 1, 3)
        V_c[:, :, :clen] = v[:, t0:t1].permute(0, 2, 1, 3)
        U_c[:, :, :clen] = U_buf[:, t0:t1].permute(0, 2, 1, 3).float()
        dR_c[:, :, :clen] = gr[:, t0:t1].permute(0, 2, 1, 3)
        a_c[:, :, :clen] = a[:, t0:t1].permute(0, 2, 1)
        b_c[:, :, :clen] = bt[:, t0:t1].permute(0, 2, 1)
        if t0 > 0:
            P_c[:, :, 0] = k[:, t0 - 1]
        if clen > 1:
            P_c[:, :, 1:clen] = k[:, t0:t1 - 1].permute(0, 2, 1, 3)

        iz = (a_c <= 1e-30).to(torch.int32)
        la = torch.where(iz > 0, torch.zeros_like(a_c), torch.log(a_c.clamp_min(1e-30)))
        zc = iz.cumsum(-1)
        gc = la.cumsum(-1)
        zp = zc - iz
        gp = gc - la
        gamma = torch.where(zc == 0, torch.exp(gc.clamp_min(-100.0)), torch.zeros_like(a_c))
        gamma_prev = torch.where(zp == 0, torch.exp(gp.clamp_min(-100.0)), torch.zeros_like(a_c))
        Gamma = torch.where((causal_low > 0)[None, None] & ((zc[..., :, None] - zc[..., None, :]) == 0),
                            torch.exp((gc[..., :, None] - gc[..., None, :]).clamp_min(-100.0)),
                            torch.zeros_like(causal_low)[None, None])
        Gamma_prev = torch.where(strict_low_b[None, None] & ((zp[..., :, None] - zc[..., None, :]) == 0),
                                 torch.exp((gp[..., :, None] - gc[..., None, :]).clamp_min(-100.0)),
                                 torch.zeros_like(strict_low)[None, None])

        PPt = torch.matmul(P_c, P_c.mT)
        QPt = torch.matmul(Q_c, P_c.mT)
        A_mat = (b_c[..., None] * Gamma * strict_low[None, None]) * PPt
        T_inv = eye_c.view(1, 1, C, C).expand(B, H, C, C).clone()
        for stage in range(5):
            m = 1 << stage
            om = ((offs[:, None] // (2 * m)) == (offs[None, :] // (2 * m))) & ((offs[:, None] // m) > (offs[None, :] // m))
            A_s = torch.where(om[None, None], A_mat, torch.zeros_like(A_mat))
            T_inv = T_inv - torch.matmul(torch.matmul(T_inv, A_s), T_inv)

        M_causal = (Gamma * causal_low[None, None]) * QPt
        P_end = Gamma[:, :, -1, :, None] * P_c
        dU = torch.matmul(M_causal.mT, dR_c) + torch.matmul(P_end, dS_n.mT)
        Z = torch.matmul(T_inv.mT, dU)
        dV_c = b_c[..., None] * Z
        dM = torch.matmul(dR_c, U_c.mT) * causal_low[None, None]
        dA = -torch.matmul(Z, U_c.mT) * strict_low[None, None]
        B0 = torch.matmul(P_c, S0.mT)
        Q0 = torch.matmul(Q_c, S0.mT)

        dbt_c = (Z * (V_c - gamma[..., None] * B0)).sum(-1) + (dA * Gamma * PPt).sum(-1)
        dQ_c = torch.matmul(gamma[..., None] * dR_c, S0) + torch.matmul(dM * Gamma, P_c)
        UdS = torch.matmul(U_c, dS_n)
        dA_sym = dA * (b_c[..., None] * Gamma)
        dP_c = (Gamma[:, :, -1, :, None] * UdS
                - torch.matmul((b_c * gamma)[..., None] * Z, S0)
                + torch.matmul((dM * Gamma).mT, Q_c)
                + torch.matmul(dA_sym + dA_sym.mT, P_c))

        dk_c = dQ_c + torch.matmul(S_up[None, None], dP_c)
        dP0[:, ck] = dP_c[:, :, 0]

        dgamma = (dR_c * Q0).sum(-1) - b_c * (Z * B0).sum(-1)
        dgamma[:, :, -1] += (dS_n * S0).sum(dim=(-2, -1))
        dGamma = dM * QPt + dA * (b_c[..., None] * PPt)
        dGamma[:, :, -1, :] += (UdS * P_c).sum(-1)
        dGamma = dGamma * strict_low[None, None]
        da_c = gamma_prev * (dgamma[..., None] * Gamma).sum(-2) + (torch.matmul(Gamma.mT, dGamma) * Gamma_prev).sum(-1)

        dv[:, t0:t1] = dV_c[:, :, :clen].permute(0, 2, 1, 3)
        dk[:, t0:t1] = dk_c[:, :, :clen].permute(0, 2, 1, 3)
        da[:, t0:t1] = da_c[:, :, :clen].permute(0, 2, 1)
        dbt[:, t0:t1] = dbt_c[:, :, :clen].permute(0, 2, 1)

    if nck > 1:
        dk[:, C - 1:(nck - 1) * C:C] += dP0[:, 1:]
    return dk.to(k_dt), dv.to(v_dt), da.to(a_dt), dbt.to(bt_dt)


def _gdelta_v3_fwd_impl(k, v, a, bt, bf16_buf):
    B, T, H, P = k.shape
    C = GDELTA_V3_CHUNK
    nck = max(1, (T + C - 1) // C)
    if triton_available() and k.is_cuda:
        P_PAD = 32 if P >= 32 else 16
        prec = _gdelta_v3_prec()
        buf_dt = torch.bfloat16 if bf16_buf else torch.float32
        r = torch.empty((B, T, H, P), device=k.device, dtype=torch.float32)
        Sck = torch.empty((B, nck, H, P, P), device=k.device, dtype=torch.float32)
        W_buf = torch.empty((B, T, H, P), device=k.device, dtype=buf_dt)
        U_buf = torch.empty((B, T, H, P), device=k.device, dtype=buf_dt)
        if T > 0:
            glast = torch.empty((B, nck, H), device=k.device, dtype=torch.float32)
            Glast = torch.empty((B, T, H), device=k.device, dtype=torch.float32)
            _gdelta_v3_prep_fwd_kernel[(B * H, nck)](
                k, v, a, bt, W_buf, U_buf, glast, Glast, T, H, nck,
                P=P, P_PAD=P_PAD, PREC=prec, num_warps=4)
            _gdelta_v3_state_fwd_kernel[(B * H,)](
                k, W_buf, U_buf, glast, Glast, Sck, T, H, nck,
                P=P, P_PAD=P_PAD, PREC=prec, num_warps=4)
            _gdelta_v3_out_fwd_kernel[(B * H, nck)](
                k, a, U_buf, Sck, r, T, H, nck,
                P=P, P_PAD=P_PAD, PREC=prec, num_warps=4)
        return r, Sck, W_buf, U_buf
    return _gdelta_v3_fwd_cpu(k, v, a, bt, bf16_buf=bool(bf16_buf))


def _gdelta_v3_bwd_impl(k, v, a, bt, Sck, W_buf, U_buf, gr):
    B, T, H, P = k.shape
    C = GDELTA_V3_CHUNK
    nck = Sck.shape[1]
    if triton_available() and k.is_cuda:
        P_PAD = 32 if P >= 32 else 16
        prec = _gdelta_v3_prec()
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        da = torch.empty_like(a)
        dbt = torch.empty_like(bt)
        if T > 0:
            dSck = torch.empty((B, nck, H, P, P), device=k.device, dtype=torch.float32)
            dP0 = torch.empty((B, nck, H, P), device=k.device, dtype=torch.float32)
            _gdelta_v3_bwd_ds_kernel[(B * H,)](
                k, a, W_buf, gr, dSck, T, H, nck,
                P=P, P_PAD=P_PAD, PREC=prec, num_warps=4)
            _gdelta_v3_bwd_intra_kernel[(B * H, nck)](
                k, v, a, bt, Sck, dSck, U_buf, gr,
                dk, dv, da, dbt, dP0, T, H, nck,
                P=P, P_PAD=P_PAD, PREC=prec, num_warps=4)
            if nck > 1:
                dk[:, C - 1:(nck - 1) * C:C] += dP0[:, 1:].to(dk.dtype)
        return dk, dv, da, dbt
    return _gdelta_v3_bwd_cpu(k, v, a, bt, Sck, W_buf, U_buf, gr)


class GDeltaTritonV3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, a, bt, bf16_buf):
        r, Sck, W_buf, U_buf = _gdelta_v3_fwd_impl(k, v, a, bt, bf16_buf)
        ctx.save_for_backward(k, v, a, bt, Sck, W_buf, U_buf)
        return r

    @staticmethod
    def backward(ctx, gr):
        k, v, a, bt, Sck, W_buf, U_buf = ctx.saved_tensors
        dk, dv, da, dbt = _gdelta_v3_bwd_impl(k, v, a, bt, Sck, W_buf, U_buf, gr.float().contiguous())
        return dk, dv, da, dbt, None


def _node_norm_act_reference(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
    """Exact differentiable PyTorch reference for fused node + norm + act (trim_fusion_gate, g2=0)."""
    dt = h_l.dtype
    N, nb, _ = h_l.shape
    g = torch.sigmoid(g_logits.float())
    hl, hr = h_l.float(), h_r.float()
    v0 = torch.einsum('kij,nkj->nki', R_L.float(), hl[..., 1:])
    v1 = torch.einsum('kij,nkj->nki', R_R.float(), hr[..., 1:])
    g0 = g[:, 0].unsqueeze(-1)
    g1 = g[:, 1].unsqueeze(-1)
    fs = g[:, 0] * hl[..., 0] + g[:, 1] * hr[..., 0]
    fv = g0 * v0 + g1 * v1
    ov = torch.einsum('kij,nkj->nki', R_O.float(), fv)
    parent = torch.cat([fs.unsqueeze(-1), ov], -1).reshape(N, 4 * nb)
    if norm_mode_id == 0:
        parent = torch.nn.functional.layer_norm(parent, (4 * nb,), nw.float(), nb_bias.float(), float(eps))
    elif norm_mode_id == 1:
        rms = torch.sqrt((parent * parent).mean(-1, keepdim=True) + float(eps))
        parent = ((parent / rms).reshape(N, nb, 4) * nw.float()[None, :, None]).reshape(N, 4 * nb)
    else:
        pb = parent.reshape(N, nb, 4)
        rms = torch.sqrt((pb * pb).mean(-1, keepdim=True) + float(eps))
        parent = (pb / rms * nw.float()[None, :, None]).reshape(N, 4 * nb)
    if act_on:
        parent = torch.tanh(parent) + 0.1 * parent
    return parent.to(dt)


def _norm_bwd_grad_w(dz_out, xh_out, nw, nbias, norm_mode_id):
    if norm_mode_id == 0:
        dnw = (dz_out * xh_out).sum(dim=0).reshape(nw.shape).to(nw.dtype)
        dnb = dz_out.sum(dim=0).reshape(nbias.shape).to(nbias.dtype)
    else:
        dnw = (dz_out * xh_out).sum(dim=(0, 2)).reshape(nw.shape).to(nw.dtype)
        dnb = torch.zeros_like(nbias)
    return dnw, dnb


def _node_norm_act_v3_fwd_impl(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
    if triton_available() and h_l.is_cuda:
        N, nb, _ = h_l.shape
        h_lc = h_l if (h_l.stride(1) == 4 and h_l.stride(2) == 1) else h_l.contiguous()
        h_rc = h_r if (h_r.stride(1) == 4 and h_r.stride(2) == 1) else h_r.contiguous()
        Rl = R_L.reshape(nb, 9).float().contiguous()
        Rr = R_R.reshape(nb, 9).float().contiguous()
        Ro = R_O.reshape(nb, 9).float().contiguous()
        glc = g_logits.contiguous()
        nwc = nw.float().contiguous()
        nbc = nb_bias.float().contiguous()
        out = torch.empty((N, 4 * nb), device=h_l.device, dtype=h_l.dtype)
        BLOCK_NB = triton.next_power_of_2(nb)
        rows_per_cta = 8 if N >= 512 else 1
        n_tiles = (N + rows_per_cta - 1) // rows_per_cta
        _node_norm_act_v3_fwd_kernel[(n_tiles,)](
            h_lc, h_rc, Rl, Rr, Ro, glc, nwc, nbc, out,
            h_lc.stride(0), h_rc.stride(0), out.stride(0),
            N, nb, float(eps),
            BLOCK_NB=BLOCK_NB, NORM_MODE=int(norm_mode_id), ACT_ON=int(bool(act_on)),
            ROWS_PER_CTA=rows_per_cta, num_warps=4,
        )
        return out
    return _node_norm_act_reference(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps)


def _node_norm_act_v3_bwd_impl(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps):
    N, nb, _ = h_l.shape
    if triton_available() and h_l.is_cuda:
        h_lc = h_l if (h_l.stride(1) == 4 and h_l.stride(2) == 1) else h_l.contiguous()
        h_rc = h_r if (h_r.stride(1) == 4 and h_r.stride(2) == 1) else h_r.contiguous()
        gyc = gy.contiguous() if gy.stride(-1) != 1 else gy
        Rl = R_L.reshape(nb, 9).float().contiguous()
        Rr = R_R.reshape(nb, 9).float().contiguous()
        Ro = R_O.reshape(nb, 9).float().contiguous()
        glc = g_logits.contiguous()
        nwc = nw.float().contiguous()
        nbc = nb_bias.float().contiguous()
        dh_l = torch.empty((N, nb, 4), device=h_l.device, dtype=h_l.dtype)
        dh_r = torch.empty((N, nb, 4), device=h_r.device, dtype=h_r.dtype)
        dgl = torch.empty((N, 2, nb), device=h_l.device, dtype=g_logits.dtype)
        BLOCK_NB = triton.next_power_of_2(nb)
        rows_per_cta = 16 if N >= 512 else 4
        n_tiles = max(1, (N + rows_per_cta - 1) // rows_per_cta)
        p_dR = torch.empty((n_tiles, 3, nb, 9), device=h_l.device, dtype=torch.float32)
        w_dim = (4 * nb) if int(norm_mode_id) == 0 else nb
        p_dnw = torch.empty((n_tiles, w_dim), device=h_l.device, dtype=torch.float32)
        p_dnb = (torch.empty((n_tiles, 4 * nb), device=h_l.device, dtype=torch.float32)
                 if int(norm_mode_id) == 0 else p_dnw)
        _node_norm_act_v3_bwd_kernel[(n_tiles,)](
            h_lc, h_rc, Rl, Rr, Ro, glc, nwc, nbc, gyc,
            dh_l, dh_r, dgl, p_dR, p_dnw, p_dnb,
            h_lc.stride(0), h_rc.stride(0), gyc.stride(0), dh_l.stride(0), dh_r.stride(0),
            N, nb, float(eps),
            BLOCK_NB=BLOCK_NB, NORM_MODE=int(norm_mode_id), ACT_ON=int(bool(act_on)),
            ROWS_PER_CTA=rows_per_cta, num_warps=4,
        )
        dR_sum = p_dR.sum(dim=0)
        dR_L = dR_sum[0].view(nb, 3, 3).to(R_L.dtype, copy=True)
        dR_R = dR_sum[1].view(nb, 3, 3).to(R_R.dtype, copy=True)
        dR_O = dR_sum[2].view(nb, 3, 3).to(R_O.dtype, copy=True)
        dnw = p_dnw.sum(dim=0).reshape(nw.shape).to(nw.dtype)
        dnb = (p_dnb.sum(dim=0).reshape(nb_bias.shape).to(nb_bias.dtype)
               if int(norm_mode_id) == 0 else torch.zeros_like(nb_bias))
        return dh_l, dh_r, dR_L, dR_R, dR_O, dgl, dnw, dnb
    # Analytic reference backward on CPU/MPS (safe inside custom_op where Autograd key is excluded)
    hl, hr = h_l.float(), h_r.float()
    Rl, Rr, Ro = R_L.float(), R_R.float(), R_O.float()
    g = torch.sigmoid(g_logits.float())
    g0, g1 = g[:, 0], g[:, 1]
    v0 = torch.einsum('kij,nkj->nki', Rl, hl[..., 1:])
    v1 = torch.einsum('kij,nkj->nki', Rr, hr[..., 1:])
    fs = g0 * hl[..., 0] + g1 * hr[..., 0]
    fv = g0.unsqueeze(-1) * v0 + g1.unsqueeze(-1) * v1
    ov = torch.einsum('kij,nkj->nki', Ro, fv)
    o = torch.cat([fs.unsqueeze(-1), ov], -1)
    gyb = gy.float().reshape(N, nb, 4)

    def _dact(z_t):
        if not act_on:
            return gyb
        ev = torch.exp(-2.0 * z_t.abs())
        return gyb * (4.0 * ev / ((1.0 + ev) * (1.0 + ev)) + 0.1)

    if norm_mode_id == 0:
        D = 4.0 * nb
        mu = o.reshape(N, -1).mean(-1, keepdim=True).unsqueeze(-1)
        c = o - mu
        inv_std = torch.rsqrt((c * c).reshape(N, -1).mean(-1, keepdim=True).unsqueeze(-1) + float(eps))
        xh = c * inv_std
        w = nw.float().reshape(1, nb, 4)
        z = xh * w + nb_bias.float().reshape(1, nb, 4)
        dz = _dact(z)
        dxh = dz * w
        s_dxh = dxh.reshape(N, -1).sum(-1).view(N, 1, 1)
        s_dxh_xh = (dxh * xh).reshape(N, -1).sum(-1).view(N, 1, 1)
        do = (dxh - (s_dxh + xh * s_dxh_xh) / D) * inv_std
        dnw = (dz * xh).sum(0).reshape(nw.shape).to(nw.dtype)
        dnb = dz.sum(0).reshape(nb_bias.shape).to(nb_bias.dtype)
    elif norm_mode_id == 1:
        D = 4.0 * nb
        inv_std = torch.rsqrt((o * o).reshape(N, -1).mean(-1, keepdim=True).unsqueeze(-1) + float(eps))
        xh = o * inv_std
        w = nw.float().view(1, nb, 1)
        dz = _dact(xh * w)
        dxh = dz * w
        s_dxh_xh = (dxh * xh).reshape(N, -1).sum(-1).view(N, 1, 1)
        do = (dxh - xh * (s_dxh_xh / D)) * inv_std
        dnw = (dz * xh).sum(dim=(0, 2)).reshape(nw.shape).to(nw.dtype)
        dnb = torch.zeros_like(nb_bias)
    else:
        inv_std = torch.rsqrt((o * o).mean(-1, keepdim=True) + float(eps))
        xh = o * inv_std
        w = nw.float().view(1, nb, 1)
        dz = _dact(xh * w)
        dxh = dz * w
        s_dxh_xh = (dxh * xh).mean(-1, keepdim=True)
        do = (dxh - xh * s_dxh_xh) * inv_std
        dnw = (dz * xh).sum(dim=(0, 2)).reshape(nw.shape).to(nw.dtype)
        dnb = torch.zeros_like(nb_bias)

    ds_out, dov_t = do[..., 0], do[..., 1:]
    dfv = torch.einsum('kij,nki->nkj', Ro, dov_t)
    dg0 = ds_out * hl[..., 0] + (dfv * v0).sum(-1)
    dg1 = ds_out * hr[..., 0] + (dfv * v1).sum(-1)
    dgl = torch.stack([dg0 * g0 * (1.0 - g0), dg1 * g1 * (1.0 - g1)], dim=1).to(g_logits.dtype)
    dv0_t = g0.unsqueeze(-1) * dfv
    dv1_t = g1.unsqueeze(-1) * dfv
    dvl = torch.einsum('kij,nki->nkj', Rl, dv0_t)
    dvr = torch.einsum('kij,nki->nkj', Rr, dv1_t)
    dh_l = torch.cat([(g0 * ds_out).unsqueeze(-1), dvl], -1).to(h_l.dtype)
    dh_r = torch.cat([(g1 * ds_out).unsqueeze(-1), dvr], -1).to(h_r.dtype)
    dR_L = torch.einsum('nki,nkj->kij', dv0_t, hl[..., 1:]).to(R_L.dtype)
    dR_R = torch.einsum('nki,nkj->kij', dv1_t, hr[..., 1:]).to(R_R.dtype)
    dR_O = torch.einsum('nki,nkj->kij', dov_t, fv).to(R_O.dtype)
    return dh_l, dh_r, dR_L, dR_R, dR_O, dgl, dnw, dnb


def _node_norm_act_pair_v3_fwd_impl(pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
    N, two_d = pair_2d.shape
    d = two_d // 2
    nb = d // 4
    h_l = pair_2d[:, :d].view(N, nb, 4)
    h_r = pair_2d[:, d:].view(N, nb, 4)
    return _node_norm_act_v3_fwd_impl(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps)


def _node_norm_act_pair_v3_bwd_impl(pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps):
    N, two_d = pair_2d.shape
    d = two_d // 2
    nb = d // 4
    h_l = pair_2d[:, :d].view(N, nb, 4)
    h_r = pair_2d[:, d:].view(N, nb, 4)
    if triton_available() and pair_2d.is_cuda:
        p_c = pair_2d if pair_2d.stride(1) == 1 else pair_2d.contiguous()
        h_lc = p_c[:, :d].view(N, nb, 4)
        h_rc = p_c[:, d:].view(N, nb, 4)
        gyc = gy.contiguous() if gy.stride(-1) != 1 else gy
        Rl = R_L.reshape(nb, 9).float().contiguous()
        Rr = R_R.reshape(nb, 9).float().contiguous()
        Ro = R_O.reshape(nb, 9).float().contiguous()
        glc = g_logits.contiguous()
        nwc = nw.float().contiguous()
        nbc = nb_bias.float().contiguous()
        dpair = torch.empty((N, two_d), device=pair_2d.device, dtype=pair_2d.dtype)
        dh_lv = dpair[:, :d].view(N, nb, 4)
        dh_rv = dpair[:, d:].view(N, nb, 4)
        dgl = torch.empty((N, 2, nb), device=pair_2d.device, dtype=g_logits.dtype)
        BLOCK_NB = triton.next_power_of_2(nb)
        rows_per_cta = 16 if N >= 512 else 4
        n_tiles = max(1, (N + rows_per_cta - 1) // rows_per_cta)
        p_dR = torch.empty((n_tiles, 3, nb, 9), device=pair_2d.device, dtype=torch.float32)
        w_dim = (4 * nb) if int(norm_mode_id) == 0 else nb
        p_dnw = torch.empty((n_tiles, w_dim), device=pair_2d.device, dtype=torch.float32)
        p_dnb = (torch.empty((n_tiles, 4 * nb), device=pair_2d.device, dtype=torch.float32)
                 if int(norm_mode_id) == 0 else p_dnw)
        _node_norm_act_v3_bwd_kernel[(n_tiles,)](
            h_lc, h_rc, Rl, Rr, Ro, glc, nwc, nbc, gyc,
            dh_lv, dh_rv, dgl, p_dR, p_dnw, p_dnb,
            h_lc.stride(0), h_rc.stride(0), gyc.stride(0), dpair.stride(0), dpair.stride(0),
            N, nb, float(eps),
            BLOCK_NB=BLOCK_NB, NORM_MODE=int(norm_mode_id), ACT_ON=int(bool(act_on)),
            ROWS_PER_CTA=rows_per_cta, num_warps=4,
        )
        dR_sum = p_dR.sum(dim=0)
        dR_L = dR_sum[0].view(nb, 3, 3).to(R_L.dtype, copy=True)
        dR_R = dR_sum[1].view(nb, 3, 3).to(R_R.dtype, copy=True)
        dR_O = dR_sum[2].view(nb, 3, 3).to(R_O.dtype, copy=True)
        dnw = p_dnw.sum(dim=0).reshape(nw.shape).to(nw.dtype)
        dnb = (p_dnb.sum(dim=0).reshape(nb_bias.shape).to(nb_bias.dtype)
               if int(norm_mode_id) == 0 else torch.zeros_like(nb_bias))
        return dpair, dR_L, dR_R, dR_O, dgl, dnw, dnb
    dh_l, dh_r, dR_L, dR_R, dR_O, dgl, dnw, dnb = _node_norm_act_v3_bwd_impl(
        h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps)
    dpair = torch.cat([dh_l.reshape(N, d), dh_r.reshape(N, d)], dim=-1)
    return dpair, dR_L, dR_R, dR_O, dgl, dnw, dnb


class FusedNodeNormActV3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
        out = _node_norm_act_v3_fwd_impl(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps)
        ctx.save_for_backward(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias)
        ctx.meta = (norm_mode_id, act_on, eps)
        return out

    @staticmethod
    def backward(ctx, gy):
        h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias = ctx.saved_tensors
        norm_mode_id, act_on, eps = ctx.meta
        grads = _node_norm_act_v3_bwd_impl(
            h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps)
        return (*grads, None, None, None)


class FusedNodeNormActPairV3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
        out = _node_norm_act_pair_v3_fwd_impl(
            pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps)
        ctx.save_for_backward(pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias)
        ctx.meta = (norm_mode_id, act_on, eps)
        return out

    @staticmethod
    def backward(ctx, gy):
        pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias = ctx.saved_tensors
        norm_mode_id, act_on, eps = ctx.meta
        grads = _node_norm_act_pair_v3_bwd_impl(
            pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps)
        return (*grads, None, None, None)


class GDeltaTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, a, bt):
        r, Sck = _gdelta_fwd_impl(k, v, a, bt)
        ctx.save_for_backward(k, v, a, bt, Sck)
        return r

    @staticmethod
    def backward(ctx, gr):
        k, v, a, bt, Sck = ctx.saved_tensors
        return _gdelta_bwd_impl(k, v, a, bt, Sck, gr.to(k.dtype).contiguous())


# ---------------------------------------------------------------------------
# torch.compile safety: the kernels are exposed as torch.library custom
# ops. Called through autograd.Function directly, dynamo traces INTO the
# Triton launches and must infer which buffers each kernel writes; on CUDA
# that inference lost the backward's dv0/dv1/fv buffers, so the compiled
# model got ZERO gradients for rot_free (and some norms) while the loss
# matched (experiments/device_check.py, A100, 2026-10-01). A custom op is
# opaque to the compiler -- explicit inputs, fresh outputs, a fake (shape)
# implementation and an explicit backward op -- so nothing can be dropped.
# The op bodies are the unchanged FusedNodeTriton / FusedActTriton code.
# ---------------------------------------------------------------------------
class _Ctx:
    """Stand-in for autograd's ctx so the Function bodies run as plain
    functions inside the custom ops."""
    saved_tensors = ()

    def save_for_backward(self, *t):
        self.saved_tensors = t


def _node_fwd_impl(h_l, h_r, R_L, R_R, R_O, g):
    return FusedNodeTriton.forward(_Ctx(), h_l, h_r, R_L, R_R, R_O, g).to(h_l.dtype).contiguous()


def _node_bwd_impl(h_l, h_r, R_L, R_R, R_O, g, gout):
    ctx = _Ctx()
    ctx.saved_tensors = (h_l, h_r, R_L, R_R, R_O,
                         g.to(h_l.dtype) if g.dtype != h_l.dtype else g)
    grads = FusedNodeTriton.backward(ctx, gout)
    return tuple(gr.to(x.dtype).contiguous() for gr, x in zip(grads, (h_l, h_r, R_L, R_R, R_O, g)))


def _act_fwd_impl(x):
    return FusedActTriton.forward(_Ctx(), x).to(x.dtype).contiguous()


def _act_bwd_impl(x, gy):
    ctx = _Ctx()
    ctx.saved_tensors = (x,)
    return FusedActTriton.backward(ctx, gy).to(x.dtype).contiguous()


# OFF by default (2026-10-01): the custom-op path is CPU-verified only; its
# first A100 run (d3072) went non-finite from step 147, while the
# autograd.Function path trained the whole ladder cleanly. Until it is
# verified on a GPU, training keeps the ladder's path (with which compiled
# training leaves rot_free at its init -- Recall research §8e).
# Opt in with OPERA_TRITON_CUSTOM_OP=1.
import os as _os
_USE_CUSTOM_OP = (_os.environ.get('OPERA_TRITON_CUSTOM_OP') == '1'
                  and hasattr(torch.library, 'custom_op'))

if _USE_CUSTOM_OP:
    from torch import Tensor

    @torch.library.custom_op("opera::fused_node", mutates_args=())
    def _fused_node_op(h_l: Tensor, h_r: Tensor, R_L: Tensor, R_R: Tensor,
                       R_O: Tensor, g: Tensor) -> Tensor:
        return _node_fwd_impl(h_l, h_r, R_L, R_R, R_O, g)

    @_fused_node_op.register_fake
    def _(h_l, h_r, R_L, R_R, R_O, g):
        # contiguous, like the real kernel output (empty_like would copy a
        # strided input's layout and the compiled graph would misread it)
        return h_l.new_empty(h_l.shape)

    @torch.library.custom_op("opera::fused_node_bwd", mutates_args=())
    def _fused_node_bwd_op(h_l: Tensor, h_r: Tensor, R_L: Tensor, R_R: Tensor,
                           R_O: Tensor, g: Tensor, gout: Tensor
                           ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return _node_bwd_impl(h_l, h_r, R_L, R_R, R_O, g, gout)

    @_fused_node_bwd_op.register_fake
    def _(h_l, h_r, R_L, R_R, R_O, g, gout):
        return tuple(t.new_empty(t.shape) for t in (h_l, h_r, R_L, R_R, R_O, g))

    def _node_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _node_backward(ctx, gout):
        return _fused_node_bwd_op(*ctx.saved_tensors, gout.contiguous())

    _fused_node_op.register_autograd(_node_backward, setup_context=_node_setup)

    @torch.library.custom_op("opera::fused_act", mutates_args=())
    def _fused_act_op(x: Tensor) -> Tensor:
        return _act_fwd_impl(x)

    @_fused_act_op.register_fake
    def _(x):
        return x.new_empty(x.shape)

    @torch.library.custom_op("opera::fused_act_bwd", mutates_args=())
    def _fused_act_bwd_op(x: Tensor, gy: Tensor) -> Tensor:
        return _act_bwd_impl(x, gy)

    @_fused_act_bwd_op.register_fake
    def _(x, gy):
        return x.new_empty(x.shape)

    def _act_setup(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    def _act_backward(ctx, gy):
        return _fused_act_bwd_op(ctx.saved_tensors[0], gy.contiguous())

    _fused_act_op.register_autograd(_act_backward, setup_context=_act_setup)

    @torch.library.custom_op("opera::gdelta", mutates_args=())
    def _gdelta_op_fn(k: Tensor, v: Tensor, a: Tensor, bt: Tensor
                      ) -> tuple[Tensor, Tensor]:
        return _gdelta_fwd_impl(k, v, a, bt)

    @_gdelta_op_fn.register_fake
    def _(k, v, a, bt):
        B, T, H, P = k.shape
        nck = max(1, (T + 15) // 16)
        return (k.new_empty(k.shape, dtype=torch.float32),
                k.new_empty((B, nck, H, P, P), dtype=torch.float32))

    @torch.library.custom_op("opera::gdelta_bwd", mutates_args=())
    def _gdelta_bwd_op_fn(k: Tensor, v: Tensor, a: Tensor, bt: Tensor,
                          Sck: Tensor, gr: Tensor
                          ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return _gdelta_bwd_impl(k, v, a, bt, Sck, gr)

    @_gdelta_bwd_op_fn.register_fake
    def _(k, v, a, bt, Sck, gr):
        return (k.new_empty(k.shape, dtype=torch.float32),
                v.new_empty(v.shape, dtype=torch.float32),
                a.new_empty(a.shape, dtype=torch.float32),
                bt.new_empty(bt.shape, dtype=torch.float32))

    def _gdelta_setup(ctx, inputs, output):
        k, v, a, bt = inputs
        _, Sck = output
        ctx.save_for_backward(k, v, a, bt, Sck)

    def _gdelta_backward(ctx, gr, _dSck):
        k, v, a, bt, Sck = ctx.saved_tensors
        return _gdelta_bwd_op_fn(k, v, a, bt, Sck, gr.float().contiguous())

    _gdelta_op_fn.register_autograd(_gdelta_backward, setup_context=_gdelta_setup)

    def _gdelta_op(k, v, a, bt):
        return _gdelta_op_fn(k, v, a, bt)[0]

    @torch.library.custom_op("opera::gdelta_v3", mutates_args=())
    def _gdelta_v3_op_fn(k: Tensor, v: Tensor, a: Tensor, bt: Tensor, bf16_buf: bool
                         ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return _gdelta_v3_fwd_impl(k, v, a, bt, bf16_buf)

    @_gdelta_v3_op_fn.register_fake
    def _(k, v, a, bt, bf16_buf):
        B, T, H, P = k.shape
        nck = max(1, (T + GDELTA_V3_CHUNK - 1) // GDELTA_V3_CHUNK)
        buf_dt = torch.bfloat16 if bf16_buf else torch.float32
        return (k.new_empty(k.shape, dtype=torch.float32),
                k.new_empty((B, nck, H, P, P), dtype=torch.float32),
                k.new_empty(k.shape, dtype=buf_dt),
                k.new_empty(k.shape, dtype=buf_dt))

    @torch.library.custom_op("opera::gdelta_v3_bwd", mutates_args=())
    def _gdelta_v3_bwd_op_fn(k: Tensor, v: Tensor, a: Tensor, bt: Tensor,
                             Sck: Tensor, W_buf: Tensor, U_buf: Tensor, gr: Tensor
                             ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return _gdelta_v3_bwd_impl(k, v, a, bt, Sck, W_buf, U_buf, gr)

    @_gdelta_v3_bwd_op_fn.register_fake
    def _(k, v, a, bt, Sck, W_buf, U_buf, gr):
        return (k.new_empty(k.shape),
                v.new_empty(v.shape),
                a.new_empty(a.shape),
                bt.new_empty(bt.shape))

    def _gdelta_v3_setup(ctx, inputs, output):
        k, v, a, bt, _bf16_buf = inputs
        _, Sck, W_buf, U_buf = output
        ctx.save_for_backward(k, v, a, bt, Sck, W_buf, U_buf)

    def _gdelta_v3_backward(ctx, gr, _dSck, _dW, _dU):
        k, v, a, bt, Sck, W_buf, U_buf = ctx.saved_tensors
        dk, dv, da, dbt = _gdelta_v3_bwd_op_fn(k, v, a, bt, Sck, W_buf, U_buf, gr.float().contiguous())
        return dk, dv, da, dbt, None

    _gdelta_v3_op_fn.register_autograd(_gdelta_v3_backward, setup_context=_gdelta_v3_setup)

    def _gdelta_v3_op(k, v, a, bt, bf16_buf):
        return _gdelta_v3_op_fn(k, v, a, bt, bf16_buf)[0]

    @torch.library.custom_op("opera::fused_node_norm_act_v3", mutates_args=())
    def _fused_node_norm_act_v3_op(
        h_l: Tensor, h_r: Tensor, R_L: Tensor, R_R: Tensor, R_O: Tensor,
        g_logits: Tensor, nw: Tensor, nb_bias: Tensor,
        norm_mode_id: int, act_on: bool, eps: float,
    ) -> Tensor:
        return _node_norm_act_v3_fwd_impl(
            h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps)

    @_fused_node_norm_act_v3_op.register_fake
    def _(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
        N, nb, _ = h_l.shape
        return h_l.new_empty((N, 4 * nb))

    @torch.library.custom_op("opera::fused_node_norm_act_v3_bwd", mutates_args=())
    def _fused_node_norm_act_v3_bwd_op(
        h_l: Tensor, h_r: Tensor, R_L: Tensor, R_R: Tensor, R_O: Tensor,
        g_logits: Tensor, nw: Tensor, nb_bias: Tensor, gy: Tensor,
        norm_mode_id: int, act_on: bool, eps: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return _node_norm_act_v3_bwd_impl(
            h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps)

    @_fused_node_norm_act_v3_bwd_op.register_fake
    def _(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps):
        return tuple(t.new_empty(t.shape) for t in (h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias))

    def _node_v3_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:8])
        ctx.meta = inputs[8:]

    def _node_v3_backward(ctx, gy):
        grads = _fused_node_norm_act_v3_bwd_op(*ctx.saved_tensors, gy.contiguous(), *ctx.meta)
        return (*grads, None, None, None)

    _fused_node_norm_act_v3_op.register_autograd(_node_v3_backward, setup_context=_node_v3_setup)

    @torch.library.custom_op("opera::fused_node_norm_act_pair_v3", mutates_args=())
    def _fused_node_norm_act_pair_v3_op(
        pair_2d: Tensor, R_L: Tensor, R_R: Tensor, R_O: Tensor,
        g_logits: Tensor, nw: Tensor, nb_bias: Tensor,
        norm_mode_id: int, act_on: bool, eps: float,
    ) -> Tensor:
        return _node_norm_act_pair_v3_fwd_impl(
            pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps)

    @_fused_node_norm_act_pair_v3_op.register_fake
    def _(pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
        N, two_d = pair_2d.shape
        return pair_2d.new_empty((N, two_d // 2))

    @torch.library.custom_op("opera::fused_node_norm_act_pair_v3_bwd", mutates_args=())
    def _fused_node_norm_act_pair_v3_bwd_op(
        pair_2d: Tensor, R_L: Tensor, R_R: Tensor, R_O: Tensor,
        g_logits: Tensor, nw: Tensor, nb_bias: Tensor, gy: Tensor,
        norm_mode_id: int, act_on: bool, eps: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return _node_norm_act_pair_v3_bwd_impl(
            pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps)

    @_fused_node_norm_act_pair_v3_bwd_op.register_fake
    def _(pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, gy, norm_mode_id, act_on, eps):
        return tuple(t.new_empty(t.shape) for t in (pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias))

    def _node_pair_v3_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:7])
        ctx.meta = inputs[7:]

    def _node_pair_v3_backward(ctx, gy):
        grads = _fused_node_norm_act_pair_v3_bwd_op(*ctx.saved_tensors, gy.contiguous(), *ctx.meta)
        return (*grads, None, None, None)

    _fused_node_norm_act_pair_v3_op.register_autograd(_node_pair_v3_backward, setup_context=_node_pair_v3_setup)
else:                                    # default: plain autograd.Function
    _fused_node_op = FusedNodeTriton.apply
    _fused_act_op = FusedActTriton.apply
    _gdelta_op = GDeltaTriton.apply
    _gdelta_v3_op = GDeltaTritonV3.apply
    _fused_node_norm_act_v3_op = FusedNodeNormActV3.apply
    _fused_node_norm_act_pair_v3_op = FusedNodeNormActPairV3.apply


def fused_node_triton(h_l, h_r, R_L, R_R, R_O, g):
    """h_*: [N, nb, 4]; R_*: [nb, 3, 3]; g: [N, 3, nb] (post-sigmoid
    gates). Returns [N, nb, 4]. CUDA+triton port of
    metal_kernel.fused_node; same contract, same fallback math."""
    return _fused_node_op(h_l, h_r, R_L, R_R, R_O, g)


def fused_act_triton(x):
    return _fused_act_op(x)


def gdelta_triton(k, v, a, bt):
    """Fused selective-erase Gated Delta-Rule core on CUDA (Triton) for
    P in (4, 8, 16, 32); fp32 fallback elsewhere."""
    kc, vc, ac, btc = (x.float().contiguous() for x in (k, v, a, bt))
    return _gdelta_op(kc, vc, ac, btc)


def gdelta_triton_v3(k, v, a, bt):
    """Flash-OPERA v3.1 3-stage parallel chunk-32 WY Gated Delta-Rule kernel."""
    kc = k.contiguous()
    vc = v.contiguous()
    ac = a.float().contiguous()
    btc = bt.float().contiguous()
    bf16_buf = bool(
        kc.dtype == torch.bfloat16
        or (kc.is_cuda and torch.backends.cuda.matmul.allow_tf32 and torch.is_autocast_enabled())
    )
    return _gdelta_v3_op(kc, vc, ac, btc, bf16_buf)


def fused_node_norm_act_triton_v3(h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
    """Flash-OPERA register-fused node + norm + act (trim_fusion_gate, g2=0)."""
    return _fused_node_norm_act_v3_op(
        h_l, h_r, R_L, R_R, R_O, g_logits, nw, nb_bias,
        int(norm_mode_id), bool(act_on), float(eps))


def fused_node_norm_act_pair_triton_v3(pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias, norm_mode_id, act_on, eps):
    """Flash-OPERA register-fused pair_2d [N, 2d] node + norm + act."""
    return _fused_node_norm_act_pair_v3_op(
        pair_2d, R_L, R_R, R_O, g_logits, nw, nb_bias,
        int(norm_mode_id), bool(act_on), float(eps))


# ---------------------------------------------------------------------------

if triton is not None:
    @triton.jit
    def _decode_gdelta_step_kernel(
        S_ptr, kprev_ptr, yc_ptr, fg_ptr, bg_ptr,
        decay_logit_ptr, beta_bias_ptr,
        v0_ptr, gv0_ptr, r_out_ptr,
        H, beta_max,
        P: tl.constexpr, HAS_V0: tl.constexpr, IS_L0: tl.constexpr,
    ):
        """Single-step in-place Gated DeltaNet update (1 warp per head, CUDA-Graph safe)."""
        h = tl.program_id(0)
        offs_p = tl.arange(0, P)
        hp = h * P + offs_p
        D = H * P

        kr = tl.load(yc_ptr + hp).to(tl.float32)
        v = tl.load(yc_ptr + D + hp).to(tl.float32)

        if HAS_V0:
            if IS_L0:
                tl.store(v0_ptr + hp, v)
            else:
                v0 = tl.load(v0_ptr + hp).to(tl.float32)
                gv0 = tl.sigmoid(tl.load(gv0_ptr + h).to(tl.float32))
                v = v + gv0 * (v0 - v)

        # L2-normalize key (matches F.normalize(kr, dim=-1))
        k_norm = tl.sqrt(tl.maximum(tl.sum(kr * kr, axis=0), 1e-24))
        k = kr / k_norm

        fg = tl.load(fg_ptr + h).to(tl.float32) + tl.load(decay_logit_ptr + h).to(tl.float32)
        bg = tl.load(bg_ptr + h).to(tl.float32) + tl.load(beta_bias_ptr + h).to(tl.float32)
        a = tl.sigmoid(fg)
        bt = beta_max * tl.sigmoid(bg)

        kp = tl.load(kprev_ptr + hp).to(tl.float32)
        s_offs = (h * P + offs_p[:, None]) * P + offs_p[None, :]
        S_dec = tl.load(S_ptr + s_offs).to(tl.float32) * a
        v_hat = tl.sum(S_dec * kp[None, :], axis=1)
        delta = bt * (v - v_hat)
        S_new = S_dec + delta[:, None] * kp[None, :]
        tl.store(S_ptr + s_offs, S_new)
        tl.store(kprev_ptr + hp, k)

        r_h = tl.sum(S_new * k[None, :], axis=1)
        tl.store(r_out_ptr + hp, r_h)


@torch.no_grad()
def decode_node_v3_triton(
    h_l, h_r, Rl_flat, Rr_flat, Ro_flat, g_logits, nw_f, nb_f, eps, out_buf=None
):
    """Inference-only single-pair (N=1) fused compose + LayerNorm + act kernel.

    All parameter buffers (Rl_flat, Rr_flat, Ro_flat as [nb, 9] fp32; nw_f, nb_f
    as [d] fp32) are pre-packed once by OperaDecoder._FastStepEngine so replay
    performs zero allocations and is CUDA-Graph safe.
    """
    nb = Rl_flat.shape[0]
    d = 4 * nb
    if out_buf is None:
        out_buf = torch.empty((1, d), device=h_l.device, dtype=h_l.dtype)
    if triton_available() and h_l.is_cuda:
        hl_v = h_l.view(1, nb, 4)
        hr_v = h_r.view(1, nb, 4)
        gl_v = g_logits.view(1, 2, nb)
        BLOCK_NB = triton.next_power_of_2(nb)
        _node_norm_act_v3_fwd_kernel[(1,)](
            hl_v, hr_v, Rl_flat, Rr_flat, Ro_flat, gl_v, nw_f, nb_f, out_buf,
            d, d, d,
            1, nb, float(eps),
            BLOCK_NB=BLOCK_NB, NORM_MODE=0, ACT_ON=1,
            ROWS_PER_CTA=1, num_warps=4,
        )
        return out_buf
    ref = _node_norm_act_reference(
        h_l.view(1, nb, 4), h_r.view(1, nb, 4),
        Rl_flat.view(nb, 3, 3), Rr_flat.view(nb, 3, 3), Ro_flat.view(nb, 3, 3),
        g_logits.view(1, 2, nb), nw_f, nb_f, 0, True, float(eps),
    )
    out_buf.copy_(ref)
    return out_buf


@torch.no_grad()
def decode_gdelta_step_triton(
    S, kprev, yc, fg_raw, bg_raw, decay_logit, beta_bias, beta_max,
    v0_buf=None, gv0_logits=None, is_l0=False, r_out=None,
):
    """Inference-only single-step in-place Gated DeltaNet update (CUDA-Graph safe).

    Updates S [H, P, P] and kprev [H, P] in place, optionally writes or blends
    Layer-0 V0-lerp state v0_buf [H, P], and writes r_out [H * P].
    """
    H, P, _ = S.shape
    D = H * P
    if r_out is None:
        r_out = torch.empty((D,), device=S.device, dtype=torch.float32)
    has_v0 = v0_buf is not None
    if triton_available() and S.is_cuda and P in (4, 8, 16, 32):
        _v0 = v0_buf if has_v0 else kprev
        _gv0 = gv0_logits if (has_v0 and not is_l0) else decay_logit
        _decode_gdelta_step_kernel[(H,)](
            S, kprev, yc, fg_raw, bg_raw,
            decay_logit, beta_bias,
            _v0, _gv0, r_out,
            H, float(beta_max),
            P=P, HAS_V0=has_v0, IS_L0=bool(is_l0),
            num_warps=1,
        )
        return r_out
    kr = yc[:D].float().view(H, P)
    v = yc[D:].float().view(H, P)
    if has_v0:
        if is_l0:
            v0_buf.copy_(v)
        else:
            gv0 = torch.sigmoid(gv0_logits.float())
            v = v + gv0.unsqueeze(-1) * (v0_buf.float() - v)
    k = F.normalize(kr, dim=-1)
    a = torch.sigmoid(fg_raw.float() + decay_logit.float())
    bt = float(beta_max) * torch.sigmoid(bg_raw.float() + beta_bias.float())
    S_dec = a.view(H, 1, 1) * S.float()
    v_hat = torch.bmm(S_dec, kprev.float().unsqueeze(-1)).squeeze(-1)
    S_new = S_dec + torch.bmm(
        (bt.unsqueeze(-1) * (v - v_hat)).unsqueeze(-1),
        kprev.float().unsqueeze(-2),
    )
    S.copy_(S_new)
    kprev.copy_(k)
    r_out.copy_(torch.bmm(S_new, k.unsqueeze(-1)).squeeze(-1).reshape(D))
    return r_out


def _test():
    # Exactness check: full fp32 on the GPU side too. importing opera_lm's
    # model enables TF32 matmuls on CUDA (model.py); on Ampere+ that makes
    # the einsum reductions in the backward (dR_L/dR_R/dR_O) ~1e-3 relative,
    # which is a precision setting, not a kernel error (T4: no TF32).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(0)
    N, nb = 64, 16
    dev = 'cuda' if triton_available() else 'cpu'
    print(f"Testing on {dev} (triton_available={triton_available()}, "
          f"triton_import_error={_TRITON_IMPORT_ERROR})")

    h_l = torch.randn(N, nb, 4, dtype=torch.float64)
    h_r = torch.randn(N, nb, 4, dtype=torch.float64)
    q = torch.randn(2, nb, 4, dtype=torch.float64)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    def rot(w, x, y, z):
        return torch.stack([
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)

    R_L, R_R = rot(w[0], x[0], y[0], z[0]), rot(w[1], x[1], y[1], z[1])

    # (1) fallback forward matches metal_kernel.py's own verified reference
    g = torch.rand(N, 3, nb, dtype=torch.float64)
    out = _node_fwd_reference(h_l, h_r, R_L, R_R, R_L, g)
    p0, p1, geo = _fwd_reference(h_l, h_r, R_L, R_R)
    fs = g[:, 0] * p0[..., 0] + g[:, 1] * p1[..., 0] + g[:, 2] * geo[..., 0]
    fv = (g[:, 0].unsqueeze(-1) * p0[..., 1:] + g[:, 1].unsqueeze(-1) * p1[..., 1:]
          + g[:, 2].unsqueeze(-1) * geo[..., 1:])
    ov = torch.einsum('kij,nkj->nki', R_L, fv)
    e1 = max((out[..., 0] - fs).abs().max().item(), (out[..., 1:] - ov).abs().max().item())
    print(f"  (1) fallback vs metal_kernel reference: err {e1:.2e}")
    assert e1 < 1e-12

    # (2) analytic backward (fallback path) vs autograd
    args = [h_l.detach().clone().requires_grad_(True),
            h_r.detach().clone().requires_grad_(True),
            R_L.clone().requires_grad_(True),
            R_R.clone().requires_grad_(True),
            R_L.clone().requires_grad_(True),
            g.clone().requires_grad_(True)]
    out = fused_node_triton(*args)
    out.sin().sum().backward()
    ga = [a.grad.clone() for a in args]
    for a in args:
        a.grad = None
    out2 = _node_fwd_reference(*args)
    out2.sin().sum().backward()
    e2 = max((gr - a.grad).abs().max().item() for gr, a in zip(ga, args))
    print(f"  (2) analytic backward (fallback) vs autograd: err {e2:.2e}")
    assert e2 < 1e-9

    # (3) Triton vs fallback (CUDA-only)
    if triton_available():
        h32l = torch.randn(N, nb, 4, device='cuda', requires_grad=True)
        h32r = torch.randn(N, nb, 4, device='cuda', requires_grad=True)
        g32 = torch.rand(N, 3, nb, device='cuda', requires_grad=True)
        RL32 = R_L.float().to('cuda')
        RR32 = R_R.float().to('cuda')
        out_t = fused_node_triton(h32l, h32r, RL32, RR32, RL32, g32)
        (out_t * 1.7).sum().backward()
        gm = (h32l.grad.cpu().clone(), h32r.grad.cpu().clone(), g32.grad.cpu().clone())
        hl_c = h32l.detach().cpu().requires_grad_(True)
        hr_c = h32r.detach().cpu().requires_grad_(True)
        g_c = g32.detach().cpu().requires_grad_(True)
        out_f = _node_fwd_reference(hl_c, hr_c, RL32.cpu(), RR32.cpu(), RL32.cpu(), g_c)
        (out_f * 1.7).sum().backward()
        e3 = (out_t.detach().cpu() - out_f.detach()).abs().max().item()
        e4 = max((a - b.grad).abs().max().item() for a, b in zip(gm, (hl_c, hr_c, g_c)))
        print(f"  (3) Triton fwd vs fallback: err {e3:.2e}; bwd err {e4:.2e}")
        assert e3 < 1e-4 and e4 < 1e-3

        # non-orthogonal R_O (rot_mode='free'): the case an R_O^{-1}-based
        # fv-recovery trick would get wrong -- this path recomputes fv
        # in-kernel instead, so it must hold here too.
        R_O_free = (R_L + 0.7 * torch.randn(2, nb, 3, 3, dtype=torch.float64)[0]).float().to('cuda')
        ortho_err = (R_O_free.cpu().double().mT @ R_O_free.cpu().double()
                     - torch.eye(3, dtype=torch.float64)).abs().max().item()
        assert ortho_err > 0.1, "R_O_free accidentally close to orthogonal"
        h32l = torch.randn(N, nb, 4, device='cuda', requires_grad=True)
        h32r = torch.randn(N, nb, 4, device='cuda', requires_grad=True)
        g32 = torch.rand(N, 3, nb, device='cuda', requires_grad=True)
        R_O_g = R_O_free.clone().requires_grad_(True)
        out_t = fused_node_triton(h32l, h32r, RL32, RR32, R_O_g, g32)
        (out_t * 1.3).sum().backward()
        gm = (h32l.grad.cpu().clone(), h32r.grad.cpu().clone(),
              g32.grad.cpu().clone(), R_O_g.grad.cpu().clone())
        hl_c = h32l.detach().cpu().requires_grad_(True)
        hr_c = h32r.detach().cpu().requires_grad_(True)
        g_c = g32.detach().cpu().requires_grad_(True)
        R_O_c = R_O_free.detach().cpu().requires_grad_(True)
        out_f = _node_fwd_reference(hl_c, hr_c, RL32.cpu(), RR32.cpu(), R_O_c, g_c)
        (out_f * 1.3).sum().backward()
        e5 = (out_t.detach().cpu() - out_f.detach()).abs().max().item()
        e6 = max((a - b.grad).abs().max().item()
                 for a, b in zip(gm, (hl_c, hr_c, g_c, R_O_c)))
        print(f"  (3b) Triton fwd vs fallback, NON-ORTHOGONAL R_O: "
              f"fwd err {e5:.2e}; bwd err {e6:.2e}")
        assert e5 < 1e-4 and e6 < 1e-3

        # (3c) ALL SIX gradients on the GPU, eager and under torch.compile.
        # (3)/(3b) never check dR_L/dR_R, which are built from the
        # backward kernel's dv0/dv1 buffers -- exactly the buffers the
        # compiled autograd.Function path lost (rot_free got a zero
        # gradient on the A100 while the loss matched, Recall research
        # 8e). Compiled, the plain-Function path is KNOWN to fail this;
        # it is reported as a warning there and asserted only for the
        # custom-op path (OPERA_TRITON_CUSTOM_OP=1).
        def _six(fn):
            torch.manual_seed(1)
            leaves = [torch.randn(N, nb, 4, device='cuda'),
                      torch.randn(N, nb, 4, device='cuda'),
                      RL32.clone(), RR32.clone(), R_O_free.clone(),
                      torch.rand(N, 3, nb, device='cuda')]
            leaves = [t.detach().requires_grad_(True) for t in leaves]
            (fn(*leaves) * 1.1).sum().backward()
            cpu = [t.detach().cpu().requires_grad_(True) for t in leaves]
            (_node_fwd_reference(*cpu) * 1.1).sum().backward()
            names = ('h_l', 'h_r', 'R_L', 'R_R', 'R_O', 'g')
            rel = {}
            for nm, a, b in zip(names, leaves, cpu):
                ga = (torch.zeros_like(b.grad) if a.grad is None
                      else a.grad.cpu())
                rel[nm] = ((ga - b.grad).norm()
                           / b.grad.norm().clamp_min(1e-30)).item()
            return rel

        rel_e = _six(fused_node_triton)
        print("  (3c) eager, rel grad err: "
              + " ".join(f"{k} {v:.1e}" for k, v in rel_e.items()))
        assert max(rel_e.values()) < 1e-3
        try:
            rel_c = _six(torch.compile(
                lambda *a: fused_node_triton(*a), dynamic=False))
        except Exception as e:                        # pragma: no cover
            rel_c = None
            print(f"  (3c) compiled: SKIPPED ({type(e).__name__}: "
                  f"{str(e)[:100]})")
        if rel_c is not None:
            print("  (3c) compiled, rel grad err: "
                  + " ".join(f"{k} {v:.1e}" for k, v in rel_c.items()))
            if _USE_CUSTOM_OP:
                assert max(rel_c.values()) < 1e-3, \
                    "custom-op path loses gradients under torch.compile"
            elif max(rel_c.values()) > 1e-3:
                print("  (3c) WARNING: under torch.compile this path drops "
                      "gradients (rel err 1.0 = exactly zero). Training "
                      "compiled with it leaves those parameters frozen; "
                      "set OPERA_TRITON_CUSTOM_OP=1.")

        # activation
        xc = torch.randn(4096, device='cuda', requires_grad=True)
        yc = fused_act_triton(xc)
        yc.sum().backward()
        xr = xc.detach().cpu().requires_grad_(True)
        yr = torch.tanh(xr) + 0.1 * xr
        yr.sum().backward()
        e7 = max((yc.detach().cpu() - yr.detach()).abs().max().item(),
                 (xc.grad.cpu() - xr.grad).abs().max().item())
        print(f"  (4) fused_act_triton vs eager: err {e7:.2e}")
        assert e7 < 1e-4

        # (4b) EXTREME pre-activations (regression, 2026-10-01): the
        # LayerNorm output bound sqrt(d) crosses the fp32 exp-overflow
        # point x ~ 44.4 at d >= ~1937, so at the d2048/d3072 ladder
        # widths legitimate activations reach it. The old (e-1)/(e+1)
        # tanh produced nan there in BOTH forward and backward (one nan
        # loss at d2048 step 29224, an escalating rate at d3072); the
        # stable z = exp(-2|x|) form must stay finite and exact.
        xext = torch.tensor([0., 1e-6, -1e-6, 1., -1., 10., -10., 30.,
                             -30., 43., -43., 44.3, -44.3, 44.5, -44.5,
                             55.4, -55.4, 100., -100., 1e4, -1e4],
                            device='cuda', requires_grad=True)
        yext = fused_act_triton(xext)
        yext.sum().backward()
        xr2 = xext.detach().cpu().requires_grad_(True)
        yr2 = torch.tanh(xr2) + 0.1 * xr2
        yr2.sum().backward()
        assert torch.isfinite(yext).all() and torch.isfinite(xext.grad).all(), \
            "fused_act went non-finite on extreme inputs (overflow regression)"
        e8 = max((yext.detach().cpu() - yr2.detach()).abs().max().item(),
                 (xext.grad.cpu() - xr2.grad).abs().max().item())
        print(f"  (4b) fused_act_triton extreme |x|<=1e4 vs eager: "
              f"all finite, err {e8:.2e}")
        assert e8 < 1e-4
    else:
        print("  (3)/(4) SKIPPED: no CUDA+triton on this machine -- "
              "run on your GPU box (e.g. Kaggle)")

    # (5a) GDelta analytic fallback vs gdelta_reference across P and scalar/KDA a
    e5a_f = e5a_b = 0.0
    for P_t in (4, 8, 16, 32):
        for T_t in (37, 64):
            for kda_t in (False, True):
                B_t, H_t = 2, 3
                kg = torch.randn(B_t, T_t, H_t, P_t, dtype=torch.float64) * 0.25
                vg = torch.randn(B_t, T_t, H_t, P_t, dtype=torch.float64) * 0.5
                ag = torch.rand(B_t, T_t, H_t, *( (P_t,) if kda_t else () ),
                                dtype=torch.float64) * 0.7 + 0.1
                bg = torch.rand(B_t, T_t, H_t, dtype=torch.float64) * 0.8
                lvs = [t.clone().requires_grad_(True) for t in (kg, vg, ag, bg)]
                r_c, Sck_c = _gdelta_fwd_cpu(*lvs)
                dk_c, dv_c, da_c, db_c = _gdelta_bwd_cpu(
                    *lvs, Sck_c, torch.ones_like(r_c))
                # Use PyTorch autograd on gdelta_reference cast in fp64:
                refs = [t.clone().requires_grad_(True) for t in (kg, vg, ag, bg)]
                S_r = kg.new_zeros(B_t, H_t, P_t, P_t)
                kp_r = kg.new_zeros(B_t, H_t, P_t)
                rs_r = []
                for tt in range(T_t):
                    kr, vr, ar, br = refs[0][:, tt], refs[1][:, tt], refs[2][:, tt], refs[3][:, tt]
                    Sd = (ar[:, :, None, :] if kda_t else ar[:, :, None, None]) * S_r
                    vh = torch.einsum('bhij,bhj->bhi', Sd, kp_r)
                    S_r = Sd + (br[..., None] * (vr - vh)).unsqueeze(-1) * kp_r.unsqueeze(-2)
                    rs_r.append(torch.einsum('bhij,bhj->bhi', S_r, kr))
                    kp_r = kr
                r_ref = torch.stack(rs_r, dim=1)
                r_ref.sum().backward()
                e5a_f = max(e5a_f, (r_c - r_ref).abs().max().item())
                e5a_b = max(e5a_b, max((a - b.grad).abs().max().item()
                                       for a, b in zip((dk_c, dv_c, da_c, db_c), refs)))
    # Also verify GDeltaTriton autograd / custom_op wrapper on fp32 CPU:
    kw_g = [(torch.randn(2, 37, 3, 32) * 0.25).requires_grad_(True),
            (torch.randn(2, 37, 3, 32) * 0.5).requires_grad_(True),
            (torch.rand(2, 37, 3) * 0.7 + 0.1).requires_grad_(True),
            (torch.rand(2, 37, 3) * 0.8).requires_grad_(True)]
    rw = gdelta_triton(*kw_g)
    (rw * 0.7).sum().backward()
    refs_w = [t.detach().clone().requires_grad_(True) for t in kw_g]
    (gdelta_reference(*refs_w) * 0.7).sum().backward()
    e5a_w = max((a.grad - b.grad).abs().max().item() for a, b in zip(kw_g, refs_w))
    print(f"  (5a) gdelta chunked-16 analytic fwd err {e5a_f:.2e}, bwd err {e5a_b:.2e}, "
          f"wrapper fp32 err {e5a_w:.2e}")
    assert e5a_f < 1e-12 and e5a_b < 1e-12 and e5a_w < 1e-5

    # (5b) Triton gdelta kernel on CUDA (eager + torch.compile)
    if triton_available():
        for P_t in (4, 8, 16, 32):
            for kda_t in (False, True):
                torch.manual_seed(7 + P_t)
                kc = (torch.randn(2, 37, 4, P_t, device='cuda') * 0.25).requires_grad_(True)
                vc = (torch.randn(2, 37, 4, P_t, device='cuda') * 0.5).requires_grad_(True)
                ac = (torch.rand(2, 37, 4, *((P_t,) if kda_t else ()),
                                 device='cuda') * 0.7 + 0.1).requires_grad_(True)
                bc = (torch.rand(2, 37, 4, device='cuda') * 0.8).requires_grad_(True)
                rc = gdelta_triton(kc, vc, ac, bc)
                (rc * 1.3).sum().backward()
                refs_c = [t.detach().cpu().requires_grad_(True) for t in (kc, vc, ac, bc)]
                rr = gdelta_reference(*refs_c)
                (rr * 1.3).sum().backward()
                ef = (rc.detach().cpu() - rr.detach()).abs().max().item()
                eb = max((a.grad.cpu() - b.grad).abs().max().item()
                         for a, b in zip((kc, vc, ac, bc), refs_c))
                assert ef < 1e-4 and eb < 1e-3, f"P={P_t} kda={kda_t}: ef={ef} eb={eb}"
        if _USE_CUSTOM_OP:
            comp_fn = torch.compile(lambda k, v, a, b: gdelta_triton(k, v, a, b),
                                    dynamic=False)
            kc = (torch.randn(2, 37, 4, 32, device='cuda') * 0.25).requires_grad_(True)
            vc = (torch.randn(2, 37, 4, 32, device='cuda') * 0.5).requires_grad_(True)
            ac = (torch.rand(2, 37, 4, device='cuda') * 0.7 + 0.1).requires_grad_(True)
            bc = (torch.rand(2, 37, 4, device='cuda') * 0.8).requires_grad_(True)
            rc = comp_fn(kc, vc, ac, bc)
            (rc * 1.3).sum().backward()
            refs_c = [t.detach().cpu().requires_grad_(True) for t in (kc, vc, ac, bc)]
            (gdelta_reference(*refs_c) * 1.3).sum().backward()
            eb_c = max((a.grad.cpu() - b.grad).abs().max().item()
                       for a, b in zip((kc, vc, ac, bc), refs_c))
            assert eb_c < 1e-3, f"compiled gdelta_triton custom_op err {eb_c}"
            print(f"  (5b) Triton gdelta_triton P in (4,8,16,32) eager & compiled OK (comp err {eb_c:.2e})")
        else:
            print("  (5b) Triton gdelta_triton P in (4,8,16,32) eager OK")
    else:
        print("  (5b) SKIPPED: no CUDA+triton on this machine")

    # (6a) Flash-OPERA gdelta_triton_v3 CPU chunk-32 WY oracle vs gdelta_reference
    e6a = 0.0
    for P_t in (4, 8, 16, 32):
        torch.manual_seed(17 + P_t)
        kc = (torch.randn(2, 73, 3, P_t) * 0.25).requires_grad_(True)
        vc = (torch.randn(2, 73, 3, P_t) * 0.5).requires_grad_(True)
        ac_raw = torch.rand(2, 73, 3) * 0.8 + 0.1
        ac_raw[:, 19, :] = 0.0  # test exact zero reset
        ac = ac_raw.clone().requires_grad_(True)
        bc = (torch.rand(2, 73, 3) * 0.85).requires_grad_(True)
        r3 = gdelta_triton_v3(kc, vc, ac, bc)
        (r3 * 1.1).sum().backward()
        refs3 = [t.detach().clone().requires_grad_(True) for t in (kc, vc, ac, bc)]
        rr3 = gdelta_reference(*refs3)
        (rr3 * 1.1).sum().backward()
        e6a = max(e6a, (r3.detach() - rr3.detach()).abs().max().item(),
                  max((a.grad - b.grad).abs().max().item() for a, b in zip((kc, vc, ac, bc), refs3)))
    assert e6a < 2e-5, f"gdelta_triton_v3 CPU err {e6a}"

    # (6b) Flash-OPERA fused_node_norm_act_(_pair)_v3 CPU reference parity across norm modes
    e6b = 0.0
    for nm_id in (0, 1, 2):
        for act_f in (True, False):
            torch.manual_seed(29 + nm_id)
            p2d = torch.randn(N, 2 * 4 * nb, requires_grad=True)
            Rl_3 = R_L.float().clone().requires_grad_(True)
            Rr_3 = R_R.float().clone().requires_grad_(True)
            Ro_3 = (R_L + 0.3 * torch.randn(nb, 3, 3, dtype=torch.float64)).float().clone().requires_grad_(True)
            gl_3 = torch.randn(N, 2, nb, requires_grad=True)
            nw_3 = torch.randn(4 * nb if nm_id == 0 else nb, requires_grad=True)
            nb_3 = torch.randn(4 * nb if nm_id == 0 else nb, requires_grad=True)
            out_p = fused_node_norm_act_pair_triton_v3(p2d, Rl_3, Rr_3, Ro_3, gl_3, nw_3, nb_3, nm_id, act_f, 1e-5)
            (out_p * 0.9).sum().backward()
            t_ref = [t.detach().clone().requires_grad_(True) for t in (p2d, Rl_3, Rr_3, Ro_3, gl_3, nw_3, nb_3)]
            d_l = 4 * nb
            hl_r = t_ref[0][:, :d_l].view(N, nb, 4)
            hr_r = t_ref[0][:, d_l:].view(N, nb, 4)
            out_r = _node_norm_act_reference(hl_r, hr_r, *t_ref[1:], nm_id, act_f, 1e-5)
            (out_r * 0.9).sum().backward()
            e6b = max(e6b, (out_p.detach() - out_r.detach()).abs().max().item(),
                      max(((a.grad if a.grad is not None else torch.zeros_like(b.grad))
                           - (b.grad if b.grad is not None else torch.zeros_like(a.grad))).abs().max().item()
                          for a, b in zip((p2d, Rl_3, Rr_3, Ro_3, gl_3, nw_3, nb_3), t_ref)))
    assert e6b < 1e-5, f"fused_node_norm_act_pair_v3 err {e6b}"
    print(f"  (6a/b) Flash-OPERA v3 CPU chunk-32 & fused-node oracle err ({e6a:.2e}, {e6b:.2e})")

    # (6d) Single-step decode CPU fallbacks (decode_node_v3_triton & decode_gdelta_step_triton)
    torch.manual_seed(77)
    nb_c = 16
    d_c = 4 * nb_c
    hl_c = torch.randn(d_c)
    hr_c = torch.randn(d_c)
    RL_c = (torch.eye(3).unsqueeze(0) + 0.1 * torch.randn(nb_c, 3, 3)).contiguous()
    RR_c = (torch.eye(3).unsqueeze(0) + 0.1 * torch.randn(nb_c, 3, 3)).contiguous()
    RO_c = (torch.eye(3).unsqueeze(0) + 0.1 * torch.randn(nb_c, 3, 3)).contiguous()
    gl_c = torch.randn(2 * nb_c)
    nw_c = torch.randn(d_c)
    nb_b_c = torch.randn(d_c)
    out_dc = decode_node_v3_triton(
        hl_c, hr_c, RL_c.reshape(nb_c, 9), RR_c.reshape(nb_c, 9), RO_c.reshape(nb_c, 9),
        gl_c, nw_c, nb_b_c, 1e-5,
    )
    out_dc_ref = _node_norm_act_reference(
        hl_c.view(1, nb_c, 4), hr_c.view(1, nb_c, 4), RL_c, RR_c, RO_c,
        gl_c.view(1, 2, nb_c), nw_c, nb_b_c, 0, True, 1e-5,
    )
    e6da = (out_dc - out_dc_ref).abs().max().item()
    assert e6da < 2e-6, f"decode_node_v3_triton CPU err {e6da}"

    H_c, P_c = 4, 8
    e6db = 0.0
    for is_l0 in (True, False):
        S0_c = torch.randn(H_c, P_c, P_c) * 0.2
        kp0_c = F.normalize(torch.randn(H_c, P_c), dim=-1)
        yc_c = torch.randn(2 * H_c * P_c)
        fg_c = torch.randn(H_c)
        bg_c = torch.randn(H_c)
        dl_c = torch.randn(H_c)
        bb_c = torch.randn(H_c)
        v0_ct = torch.randn(H_c, P_c)
        v0_cr = v0_ct.clone()
        gv0_c = torch.randn(H_c)
        S_ct, kp_ct = S0_c.clone(), kp0_c.clone()
        r_ct = decode_gdelta_step_triton(
            S_ct, kp_ct, yc_c, fg_c, bg_c, dl_c, bb_c, 1.0,
            v0_buf=v0_ct, gv0_logits=gv0_c, is_l0=is_l0,
        )
        S_cr, kp_cr = S0_c.clone(), kp0_c.clone()
        kr_cr = yc_c[:H_c * P_c].view(H_c, P_c)
        v_cr = yc_c[H_c * P_c:].view(H_c, P_c)
        if is_l0:
            v0_cr.copy_(v_cr)
        else:
            v_cr = v_cr + torch.sigmoid(gv0_c).unsqueeze(-1) * (v0_cr - v_cr)
        k_cr = F.normalize(kr_cr, dim=-1)
        a_cr = torch.sigmoid(fg_c + dl_c)
        bt_cr = torch.sigmoid(bg_c + bb_c)
        S_dec_cr = a_cr.view(H_c, 1, 1) * S_cr
        vh_cr = torch.bmm(S_dec_cr, kp_cr.unsqueeze(-1)).squeeze(-1)
        S_new_cr = S_dec_cr + torch.bmm((bt_cr.unsqueeze(-1) * (v_cr - vh_cr)).unsqueeze(-1), kp_cr.unsqueeze(-2))
        r_cr = torch.bmm(S_new_cr, k_cr.unsqueeze(-1)).squeeze(-1).reshape(H_c * P_c)
        e6db = max(
            e6db,
            (r_ct - r_cr).abs().max().item(),
            (S_ct - S_new_cr).abs().max().item(),
            (kp_ct - k_cr).abs().max().item(),
            (v0_ct - v0_cr).abs().max().item(),
        )
    assert e6db < 2e-6, f"decode_gdelta_step_triton CPU err {e6db}"
    print(f"  (6d) Single-step decode CPU fallbacks OK (node err {e6da:.2e}, gdelta err {e6db:.2e})")

    if triton_available():
        for P_t in (4, 8, 16, 32):
            torch.manual_seed(37 + P_t)
            kc = (torch.randn(2, 73, 4, P_t, device='cuda') * 0.25).requires_grad_(True)
            vc = (torch.randn(2, 73, 4, P_t, device='cuda') * 0.5).requires_grad_(True)
            ac_raw = torch.rand(2, 73, 4, device='cuda') * 0.8 + 0.1
            ac_raw[:, 19, :] = 0.0
            ac = ac_raw.clone().requires_grad_(True)
            bc = (torch.rand(2, 73, 4, device='cuda') * 0.85).requires_grad_(True)
            rc = gdelta_triton_v3(kc, vc, ac, bc)
            (rc * 1.1).sum().backward()
            refs_c = [t.detach().cpu().requires_grad_(True) for t in (kc, vc, ac, bc)]
            rr = gdelta_reference(*refs_c)
            (rr * 1.1).sum().backward()
            ef = (rc.detach().cpu() - rr.detach()).abs().max().item()
            eb = max((a.grad.cpu() - b.grad).abs().max().item()
                     for a, b in zip((kc, vc, ac, bc), refs_c))
            assert ef < 1e-4 and eb < 1e-3, f"v3 CUDA P={P_t}: ef={ef} eb={eb}"
        # bf16 k, v check (exercises bf16_buf=True and native bf16 loads/stores)
        torch.manual_seed(41)
        kb = (torch.randn(2, 73, 4, 32, device='cuda', dtype=torch.bfloat16) * 0.25).requires_grad_(True)
        vb = (torch.randn(2, 73, 4, 32, device='cuda', dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        ab_raw = torch.rand(2, 73, 4, device='cuda') * 0.8 + 0.1
        ab_raw[:, 19, :] = 0.0
        ab = ab_raw.clone().requires_grad_(True)
        bb = (torch.rand(2, 73, 4, device='cuda') * 0.85).requires_grad_(True)
        rb = gdelta_triton_v3(kb, vb, ab, bb)
        (rb * 1.1).sum().backward()
        ref_b = [t.detach().float().cpu().requires_grad_(True) for t in (kb, vb, ab, bb)]
        rrb = gdelta_reference(*ref_b)
        (rrb * 1.1).sum().backward()
        ef_b = (rb.detach().cpu() - rrb.detach()).abs().max().item()
        eb_b = max((a.grad.float().cpu() - b.grad).abs().max().item()
                   for a, b in zip((kb, vb, ab, bb), ref_b))
        assert torch.isfinite(rb).all() and all(torch.isfinite(t.grad).all() for t in (kb, vb, ab, bb))
        assert ef_b < 3e-2 and eb_b < 3e-2, f"v3 CUDA bf16: ef={ef_b} eb={eb_b}"

        for N_t in (N, 600):
            for nm_id in (0, 1, 2):
                torch.manual_seed(43 + nm_id + N_t)
                p2d = torch.randn(N_t, 2 * 4 * nb, device='cuda', requires_grad=True)
                Rl_g = R_L.float().to('cuda').detach().requires_grad_(True)
                Rr_g = R_R.float().to('cuda').detach().requires_grad_(True)
                Ro_g = (R_L + 0.3 * torch.randn(nb, 3, 3, dtype=torch.float64)).float().to('cuda').detach().requires_grad_(True)
                gl_g = torch.randn(N_t, 2, nb, device='cuda', requires_grad=True)
                nw_g = torch.randn(4 * nb if nm_id == 0 else nb, device='cuda', requires_grad=True)
                nb_g = torch.randn(4 * nb if nm_id == 0 else nb, device='cuda', requires_grad=True)
                out_g = fused_node_norm_act_pair_triton_v3(p2d, Rl_g, Rr_g, Ro_g, gl_g, nw_g, nb_g, nm_id, True, 1e-5)
                (out_g * 0.9).sum().backward()
                t_ref = [t.detach().cpu().requires_grad_(True) for t in (p2d, Rl_g, Rr_g, Ro_g, gl_g, nw_g, nb_g)]
                hl_r = t_ref[0][:, :4 * nb].view(N_t, nb, 4)
                hr_r = t_ref[0][:, 4 * nb:].view(N_t, nb, 4)
                out_r = _node_norm_act_reference(hl_r, hr_r, *t_ref[1:], nm_id, True, 1e-5)
                (out_r * 0.9).sum().backward()
                ef = (out_g.detach().cpu() - out_r.detach()).abs().max().item()
                eb = max(((a.grad.cpu() if a.grad is not None else torch.zeros_like(b.grad))
                          - (b.grad if b.grad is not None else torch.zeros_like(a.grad.cpu()))).abs().max().item()
                         for a, b in zip((p2d, Rl_g, Rr_g, Ro_g, gl_g, nw_g, nb_g), t_ref))
                assert ef < 1e-4 and eb < 1e-3, f"v3 node N={N_t} norm={nm_id}: ef={ef} eb={eb}"
        print("  (6c) Flash-OPERA v3.1 Triton CUDA gdelta (fp32/bf16) & chunked-row node (N=64/600) OK")

        # (7) Single-step inference decode helpers (decode_node_v3_triton & decode_gdelta_step_triton)
        torch.manual_seed(77)
        nb_d = 64
        d_d = 4 * nb_d
        hl_d = torch.randn(d_d, device='cuda')
        hr_d = torch.randn(d_d, device='cuda')
        RL_d = (torch.eye(3, device='cuda').unsqueeze(0) + 0.1 * torch.randn(nb_d, 3, 3, device='cuda')).contiguous()
        RR_d = (torch.eye(3, device='cuda').unsqueeze(0) + 0.1 * torch.randn(nb_d, 3, 3, device='cuda')).contiguous()
        RO_d = (torch.eye(3, device='cuda').unsqueeze(0) + 0.1 * torch.randn(nb_d, 3, 3, device='cuda')).contiguous()
        gl_d = torch.randn(2 * nb_d, device='cuda')
        nw_d = torch.randn(d_d, device='cuda')
        nb_b_d = torch.randn(d_d, device='cuda')
        out_tri = decode_node_v3_triton(
            hl_d, hr_d, RL_d.reshape(nb_d, 9), RR_d.reshape(nb_d, 9), RO_d.reshape(nb_d, 9),
            gl_d, nw_d, nb_b_d, 1e-5,
        )
        out_ref = _node_norm_act_reference(
            hl_d.view(1, nb_d, 4), hr_d.view(1, nb_d, 4), RL_d, RR_d, RO_d,
            gl_d.view(1, 2, nb_d), nw_d, nb_b_d, 0, True, 1e-5,
        )
        e7a = (out_tri - out_ref).abs().max().item()
        assert e7a < 2e-6, f"decode_node_v3_triton err {e7a}"

        H_d, P_d = 16, 32
        e7b = 0.0
        for is_l0 in (True, False):
            S0 = torch.randn(H_d, P_d, P_d, device='cuda') * 0.2
            kp0 = F.normalize(torch.randn(H_d, P_d, device='cuda'), dim=-1)
            yc_d = torch.randn(2 * H_d * P_d, device='cuda')
            fg_d = torch.randn(H_d, device='cuda')
            bg_d = torch.randn(H_d, device='cuda')
            dl_d = torch.randn(H_d, device='cuda')
            bb_d = torch.randn(H_d, device='cuda')
            v0_t = torch.randn(H_d, P_d, device='cuda')
            v0_r = v0_t.clone()
            gv0_d = torch.randn(H_d, device='cuda')
            S_t, kp_t = S0.clone(), kp0.clone()
            r_t = decode_gdelta_step_triton(
                S_t, kp_t, yc_d, fg_d, bg_d, dl_d, bb_d, 1.0,
                v0_buf=v0_t, gv0_logits=gv0_d, is_l0=is_l0,
            )
            S_r, kp_r = S0.clone(), kp0.clone()
            kr_r = yc_d[:H_d * P_d].view(H_d, P_d)
            v_r = yc_d[H_d * P_d:].view(H_d, P_d)
            if is_l0:
                v0_r.copy_(v_r)
            else:
                v_r = v_r + torch.sigmoid(gv0_d).unsqueeze(-1) * (v0_r - v_r)
            k_r = F.normalize(kr_r, dim=-1)
            a_r = torch.sigmoid(fg_d + dl_d)
            bt_r = torch.sigmoid(bg_d + bb_d)
            S_dec_r = a_r.view(H_d, 1, 1) * S_r
            vh_r = torch.bmm(S_dec_r, kp_r.unsqueeze(-1)).squeeze(-1)
            S_new_r = S_dec_r + torch.bmm((bt_r.unsqueeze(-1) * (v_r - vh_r)).unsqueeze(-1), kp_r.unsqueeze(-2))
            r_r = torch.bmm(S_new_r, k_r.unsqueeze(-1)).squeeze(-1).reshape(H_d * P_d)
            e7b = max(
                e7b,
                (r_t - r_r).abs().max().item(),
                (S_t - S_new_r).abs().max().item(),
                (kp_t - k_r).abs().max().item(),
                (v0_t - v0_r).abs().max().item(),
            )
        assert e7b < 2e-6, f"decode_gdelta_step_triton err {e7b}"
        print(f"  (7) Single-step decode Triton kernels OK (node err {e7a:.2e}, gdelta err {e7b:.2e})")
    print("  ALL PASS")


if __name__ == '__main__':
    import sys
    if '--test' in sys.argv:
        _test()
    else:
        print(__doc__)
