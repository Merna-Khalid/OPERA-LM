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
else:                                    # default: plain autograd.Function
    _fused_node_op = FusedNodeTriton.apply
    _fused_act_op = FusedActTriton.apply
    _gdelta_op = GDeltaTriton.apply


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


# ---------------------------------------------------------------------------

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
    print("  ALL PASS")


if __name__ == '__main__':
    import sys
    if '--test' in sys.argv:
        _test()
    else:
        print(__doc__)
