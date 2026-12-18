"""Fused Metal kernel for the quaternion holographic memory core.

Replaces the bind -> decay scan -> unbind chain of
OperaSpinorFenwickTree._hmem_read (docs/OPERA_Recall_Research_2026-09-24.md
§5f: that chain is memory-bandwidth bound -- dozens of elementwise kernels
over B x T x n x 4 fp32 tensors with stored intermediates).

Per (batch b, slot s), sequentially over t (M_{-1} = 0, k_{-1} = 0):
    u_t = w_t * (k_{t-1} (x) v_t)          bind (Hamilton product)
    M_t = a_t * M_{t-1} + u_t              decayed superposition
    r_t = conj(k_t) (x) M_t                unbind
One GPU thread per (b, s) carries M in registers; forward writes r and M
(M is the only saved activation). Backward is one reverse pass with the
analytic gradients (quaternion left/right-multiplication matrices satisfy
L(p)^T = L(conj p), R(p)^T = R(conj p)):
    G_t   = k_t (x) g_t + a_{t+1} G_{t+1}                 (dL/dM_t)
    dk_t  = M_t (x) conj(g_t) + w_{t+1} (G_{t+1} (x) conj(v_{t+1}))
    dv_t  = w_t (conj(k_{t-1}) (x) G_t)
    dw_t  = sum_s <G_t, k_{t-1} (x) v_t>
    da_t  = <G_t, M_{t-1}>
Verified against PyTorch autograd of the reference implementation
(selftest test_hmem_kernel). Off-MPS, the reference (identical math) runs.
Quaternion component order (w, x, y, z), matching model.quat_mul.
"""
import torch

MSL = r"""
#include <metal_stdlib>
using namespace metal;

inline float4 qmul(float4 a, float4 b) {
    return float4(a.x*b.x - a.y*b.y - a.z*b.z - a.w*b.w,
                  a.x*b.y + a.y*b.x + a.z*b.w - a.w*b.z,
                  a.x*b.z - a.y*b.w + a.z*b.x + a.w*b.y,
                  a.x*b.w + a.y*b.z - a.z*b.y + a.w*b.x);
}
inline float4 qconj(float4 a) { return float4(a.x, -a.y, -a.z, -a.w); }
inline float4 ld4(device const float* p, uint i) {
    return float4(p[i], p[i + 1], p[i + 2], p[i + 3]);
}
inline void st4(device float* p, uint i, float4 x) {
    p[i] = x.x; p[i + 1] = x.y; p[i + 2] = x.z; p[i + 3] = x.w;
}

// k, v, r, M: [B, T, n, 4]; w: [B, T]; a: [B, T, n]. One thread per (b, s).
kernel void hmem_fwd(
    device const float* k   [[buffer(0)]],
    device const float* v   [[buffer(1)]],
    device const float* w   [[buffer(2)]],
    device const float* a   [[buffer(3)]],
    device float*       r   [[buffer(4)]],
    device float*       Mo  [[buffer(5)]],
    constant uint&      B   [[buffer(6)]],
    constant uint&      T   [[buffer(7)]],
    constant uint&      n   [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * n) return;
    uint b = tid / n, s = tid % n;
    float4 M = float4(0.0f);
    float4 kp = float4(0.0f);
    for (uint t = 0; t < T; ++t) {
        uint bt = b * T + t;
        uint i4 = (bt * n + s) * 4;
        float4 kt = ld4(k, i4);
        float4 vt = ld4(v, i4);
        M = a[bt * n + s] * M + w[bt] * qmul(kp, vt);
        st4(Mo, i4, M);
        st4(r, i4, qmul(qconj(kt), M));
        kp = kt;
    }
}

kernel void hmem_bwd(
    device const float* k   [[buffer(0)]],
    device const float* v   [[buffer(1)]],
    device const float* w   [[buffer(2)]],
    device const float* a   [[buffer(3)]],
    device const float* Mo  [[buffer(4)]],
    device const float* g   [[buffer(5)]],
    device float*       dk  [[buffer(6)]],
    device float*       dv  [[buffer(7)]],
    device float*       dwn [[buffer(8)]],
    device float*       da  [[buffer(9)]],
    constant uint&      B   [[buffer(10)]],
    constant uint&      T   [[buffer(11)]],
    constant uint&      n   [[buffer(12)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * n) return;
    uint b = tid / n, s = tid % n;
    float4 Gn = float4(0.0f);      // G_{t+1}
    float4 vn = float4(0.0f);      // v_{t+1}
    float wn = 0.0f, an = 0.0f;    // w_{t+1}, a_{t+1}
    for (int t = int(T) - 1; t >= 0; --t) {
        uint bt = b * T + uint(t);
        uint i4 = (bt * n + s) * 4;
        float4 kt = ld4(k, i4);
        float4 gt = ld4(g, i4);
        float4 Mt = ld4(Mo, i4);
        float4 vt = ld4(v, i4);
        float wt = w[bt];
        float at = a[bt * n + s];
        float4 G = qmul(kt, gt) + an * Gn;
        float4 dkt = qmul(Mt, qconj(gt)) + wn * qmul(Gn, qconj(vn));
        float4 Mp = float4(0.0f), kp = float4(0.0f);
        if (t > 0) {
            uint j4 = ((bt - 1) * n + s) * 4;
            Mp = ld4(Mo, j4);
            kp = ld4(k, j4);
        }
        st4(dk, i4, dkt);
        st4(dv, i4, wt * qmul(qconj(kp), G));
        dwn[bt * n + s] = dot(G, qmul(kp, vt));
        da[bt * n + s] = dot(G, Mp);
        Gn = G; vn = vt; wn = wt; an = at;
    }
}
"""

_lib = None


def kernel_available():
    return (torch.backends.mps.is_available()
            and hasattr(torch.mps, 'compile_shader'))


def _get_lib():
    global _lib
    if _lib is None:
        _lib = torch.mps.compile_shader(MSL)
    return _lib


def hmem_core_reference(k, v, w, a):
    """PyTorch reference (identical math): k, v [B,T,n,4] fp32, w [B,T],
    a [B,T,n]. Returns r [B,T,n,4]."""
    from .model import quat_mul, quat_mul_conj_a, _decay_scan
    kprev = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1)
    bind = quat_mul(kprev, v) * w[..., None, None]
    M = _decay_scan(a.unsqueeze(-1), bind)
    return quat_mul_conj_a(k, M)


class HmemCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, w, a):
        B, T, n, _ = k.shape
        k, v, w, a = (x.float().contiguous() for x in (k, v, w, a))
        lib = _get_lib()
        r = torch.empty_like(k)
        M = torch.empty_like(k)
        lib.hmem_fwd(k, v, w, a, r, M, B, T, n, threads=B * n)
        ctx.save_for_backward(k, v, w, a, M)
        return r

    @staticmethod
    def backward(ctx, g):
        k, v, w, a, M = ctx.saved_tensors
        B, T, n, _ = k.shape
        lib = _get_lib()
        dk, dv = torch.empty_like(k), torch.empty_like(v)
        dwn, da = torch.empty_like(a), torch.empty_like(a)
        lib.hmem_bwd(k, v, w, a, M, g.float().contiguous(), dk, dv, dwn, da,
                     B, T, n, threads=B * n)
        return dk, dv, dwn.sum(-1), da


def hmem_core(k, v, w, a):
    """Fused holographic memory core on MPS; reference elsewhere."""
    if k.device.type == 'mps' and kernel_available():
        return HmemCore.apply(k, v, w, a)
    return hmem_core_reference(k, v, w, a)


# ---------------------------------------------------------------------------
# Fused v2: the kernel reads the RAW projection y = x W^T + b (bf16 or fp32,
# no casts, no intermediates) and does key normalization, the write/forget
# sigmoids and the decay itself. Channel layout of y [B, T, C]:
#     [0, 4n) raw keys | [4n, 8n) values | 8n write logit | [8n+1, 9n+1)
#     forget logits (mode 'gated' only; the per-slot decay logit L_s is
#     added inside the kernel)
# mode 0 'none' (a = 1), 1 'fixed' (a = sigmoid(L_s)), 2 'gated'
# (a = sigmoid(y_f + L_s)). Same math as model._hmem_parts + hmem_core:
# k = kr / max(|kr|, 1e-12) (F.normalize), w = sigmoid(y_w).
# Backward returns dy (in y's dtype) and dL; the write-logit channel is the
# slot-sum of per-slot partials, reduced in PyTorch.
# ---------------------------------------------------------------------------
MSL2_TMPL = r"""
#include <metal_stdlib>
using namespace metal;
typedef TIN tin;

inline float4 qmul(float4 a, float4 b) {
    return float4(a.x*b.x - a.y*b.y - a.z*b.z - a.w*b.w,
                  a.x*b.y + a.y*b.x + a.z*b.w - a.w*b.z,
                  a.x*b.z - a.y*b.w + a.z*b.x + a.w*b.y,
                  a.x*b.w + a.y*b.z - a.z*b.y + a.w*b.x);
}
inline float4 qconj(float4 a) { return float4(a.x, -a.y, -a.z, -a.w); }
inline float4 ldy(device const tin* p, uint i) {
    return float4(float(p[i]), float(p[i + 1]), float(p[i + 2]), float(p[i + 3]));
}
inline float4 ld4(device const float* p, uint i) {
    return float4(p[i], p[i + 1], p[i + 2], p[i + 3]);
}
inline void st4(device float* p, uint i, float4 x) {
    p[i] = x.x; p[i + 1] = x.y; p[i + 2] = x.z; p[i + 3] = x.w;
}
inline float sigm(float z) { return 1.0f / (1.0f + exp(-z)); }

kernel void hmem2_fwd(
    device const tin*   y   [[buffer(0)]],
    device const float* L   [[buffer(1)]],
    device float*       r   [[buffer(2)]],
    device float*       Mo  [[buffer(3)]],
    constant uint&      B   [[buffer(4)]],
    constant uint&      T   [[buffer(5)]],
    constant uint&      n   [[buffer(6)]],
    constant uint&      C   [[buffer(7)]],
    constant uint&      mode [[buffer(8)]],
    constant uint&      knorm [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * n) return;
    uint b = tid / n, s = tid % n;
    float Ls = (mode > 0) ? L[s] : 0.0f;
    float afix = sigm(Ls);
    float4 M = float4(0.0f), kp = float4(0.0f);
    for (uint t = 0; t < T; ++t) {
        uint bt = b * T + t;
        uint yb = bt * C;
        float4 kr = ldy(y, yb + 4 * s);
        float4 kt = (knorm != 0) ? kr / max(length(kr), 1e-12f) : kr;
        float4 vt = ldy(y, yb + 4 * n + 4 * s);
        float wt = sigm(float(y[yb + 8 * n]));
        float at = (mode == 2) ? sigm(float(y[yb + 8 * n + 1 + s]) + Ls)
                               : ((mode == 1) ? afix : 1.0f);
        M = at * M + wt * qmul(kp, vt);
        uint i4 = (bt * n + s) * 4;
        st4(Mo, i4, M);
        st4(r, i4, qmul(qconj(kt), M));
        kp = kt;
    }
}

kernel void hmem2_bwd(
    device const tin*   y   [[buffer(0)]],
    device const float* L   [[buffer(1)]],
    device const float* Mo  [[buffer(2)]],
    device const float* g   [[buffer(3)]],
    device float*       dy  [[buffer(4)]],
    device float*       dwp [[buffer(5)]],
    device float*       dap [[buffer(6)]],
    constant uint&      B   [[buffer(7)]],
    constant uint&      T   [[buffer(8)]],
    constant uint&      n   [[buffer(9)]],
    constant uint&      C   [[buffer(10)]],
    constant uint&      mode [[buffer(11)]],
    constant uint&      knorm [[buffer(12)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * n) return;
    uint b = tid / n, s = tid % n;
    float Ls = (mode > 0) ? L[s] : 0.0f;
    float afix = sigm(Ls);
    float4 Gn = float4(0.0f), vn = float4(0.0f);
    float wn = 0.0f, an = 0.0f;
    // k_t for the current t (computed at the previous, later iteration
    // as its k_{t-1}); start: compute k_{T-1} directly
    uint yl = (b * T + (T - 1)) * C;
    float4 krc = ldy(y, yl + 4 * s);
    float nc = length(krc);
    float4 kc = (knorm != 0) ? krc / max(nc, 1e-12f) : krc;
    for (int t = int(T) - 1; t >= 0; --t) {
        uint bt = b * T + uint(t);
        uint yb = bt * C;
        uint i4 = (bt * n + s) * 4;
        float4 kt = kc; float nt = nc;
        float4 vt = ldy(y, yb + 4 * n + 4 * s);
        float wt = sigm(float(y[yb + 8 * n]));
        float at = (mode == 2) ? sigm(float(y[yb + 8 * n + 1 + s]) + Ls)
                               : ((mode == 1) ? afix : 1.0f);
        float4 gt = ld4(g, i4);
        float4 Mt = ld4(Mo, i4);
        float4 G = qmul(kt, gt) + an * Gn;
        float4 dkt = qmul(Mt, qconj(gt)) + wn * qmul(Gn, qconj(vn));
        float4 Mp = float4(0.0f), kp = float4(0.0f);
        float np_ = 0.0f;
        if (t > 0) {
            uint j4 = ((bt - 1) * n + s) * 4;
            Mp = ld4(Mo, j4);
            float4 krp = ldy(y, (bt - 1) * C + 4 * s);
            np_ = length(krp);
            kp = (knorm != 0) ? krp / max(np_, 1e-12f) : krp;
        }
        // through the normalization: d kr = (dk - k <k, dk>) / |kr|
        float4 dkr = (knorm == 0) ? dkt
                     : ((nt > 1e-12f) ? (dkt - kt * dot(kt, dkt)) / nt
                                      : dkt / 1e-12f);
        st4(dy, yb + 4 * s, dkr);
        st4(dy, yb + 4 * n + 4 * s, wt * qmul(qconj(kp), G));
        dwp[bt * n + s] = dot(G, qmul(kp, vt)) * wt * (1.0f - wt);
        float dat = dot(G, Mp) * at * (1.0f - at);
        dap[bt * n + s] = dat;
        if (mode == 2) dy[yb + 8 * n + 1 + s] = dat;
        Gn = G; vn = vt; wn = wt; an = at;
        kc = kp; nc = np_;
    }
}

kernel void hmem2_qk_fwd(
    device const tin*   y   [[buffer(0)]],
    device const tin*   q   [[buffer(1)]],
    device const float* L   [[buffer(2)]],
    device float*       r   [[buffer(3)]],
    device float*       Mo  [[buffer(4)]],
    constant uint&      B   [[buffer(5)]],
    constant uint&      T   [[buffer(6)]],
    constant uint&      n   [[buffer(7)]],
    constant uint&      C   [[buffer(8)]],
    constant uint&      mode [[buffer(9)]],
    constant uint&      knorm [[buffer(10)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * n) return;
    uint b = tid / n, s = tid % n;
    float Ls = (mode > 0) ? L[s] : 0.0f;
    float afix = sigm(Ls);
    float4 M = float4(0.0f), kp = float4(0.0f);
    for (uint t = 0; t < T; ++t) {
        uint bt = b * T + t;
        uint yb = bt * C;
        uint i4 = (bt * n + s) * 4;
        float4 kr = ldy(y, yb + 4 * s);
        float4 qr = ldy(q, i4);
        float4 kt = (knorm != 0) ? kr / max(length(kr), 1e-12f) : kr;
        float4 qt = (knorm != 0) ? qr / max(length(qr), 1e-12f) : qr;
        float4 vt = ldy(y, yb + 4 * n + 4 * s);
        float wt = sigm(float(y[yb + 8 * n]));
        float at = (mode == 2) ? sigm(float(y[yb + 8 * n + 1 + s]) + Ls)
                               : ((mode == 1) ? afix : 1.0f);
        M = at * M + wt * qmul(kp, vt);
        st4(Mo, i4, M);
        st4(r, i4, qmul(qconj(qt), M));
        kp = kt;
    }
}

kernel void hmem2_qk_bwd(
    device const tin*   y   [[buffer(0)]],
    device const tin*   q   [[buffer(1)]],
    device const float* L   [[buffer(2)]],
    device const float* Mo  [[buffer(3)]],
    device const float* g   [[buffer(4)]],
    device float*       dy  [[buffer(5)]],
    device float*       dq  [[buffer(6)]],
    device float*       dwp [[buffer(7)]],
    device float*       dap [[buffer(8)]],
    constant uint&      B   [[buffer(9)]],
    constant uint&      T   [[buffer(10)]],
    constant uint&      n   [[buffer(11)]],
    constant uint&      C   [[buffer(12)]],
    constant uint&      mode [[buffer(13)]],
    constant uint&      knorm [[buffer(14)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * n) return;
    uint b = tid / n, s = tid % n;
    float Ls = (mode > 0) ? L[s] : 0.0f;
    float afix = sigm(Ls);
    float4 Gn = float4(0.0f), vn = float4(0.0f);
    float wn = 0.0f, an = 0.0f;
    uint yl = (b * T + (T - 1)) * C;
    float4 krc = ldy(y, yl + 4 * s);
    float nc = length(krc);
    float4 kc = (knorm != 0) ? krc / max(nc, 1e-12f) : krc;
    for (int t = int(T) - 1; t >= 0; --t) {
        uint bt = b * T + uint(t);
        uint yb = bt * C;
        uint i4 = (bt * n + s) * 4;
        float4 kt = kc; float nt = nc;
        float4 qr = ldy(q, i4);
        float nq = length(qr);
        float4 qt = (knorm != 0) ? qr / max(nq, 1e-12f) : qr;
        float4 vt = ldy(y, yb + 4 * n + 4 * s);
        float wt = sigm(float(y[yb + 8 * n]));
        float at = (mode == 2) ? sigm(float(y[yb + 8 * n + 1 + s]) + Ls)
                               : ((mode == 1) ? afix : 1.0f);
        float4 gt = ld4(g, i4);
        float4 Mt = ld4(Mo, i4);
        float4 G = qmul(qt, gt) + an * Gn;
        float4 dqt = qmul(Mt, qconj(gt));
        float4 dkt = wn * qmul(Gn, qconj(vn));
        float4 Mp = float4(0.0f), kp = float4(0.0f);
        float np_ = 0.0f;
        if (t > 0) {
            uint j4 = ((bt - 1) * n + s) * 4;
            Mp = ld4(Mo, j4);
            float4 krp = ldy(y, (bt - 1) * C + 4 * s);
            np_ = length(krp);
            kp = (knorm != 0) ? krp / max(np_, 1e-12f) : krp;
        }
        float4 dkr = (knorm == 0) ? dkt
                     : ((nt > 1e-12f) ? (dkt - kt * dot(kt, dkt)) / nt
                                      : dkt / 1e-12f);
        float4 dqr = (knorm == 0) ? dqt
                     : ((nq > 1e-12f) ? (dqt - qt * dot(qt, dqt)) / nq
                                      : dqt / 1e-12f);
        st4(dy, yb + 4 * s, dkr);
        st4(dq, i4, dqr);
        st4(dy, yb + 4 * n + 4 * s, wt * qmul(qconj(kp), G));
        dwp[bt * n + s] = dot(G, qmul(kp, vt)) * wt * (1.0f - wt);
        float dat = dot(G, Mp) * at * (1.0f - at);
        dap[bt * n + s] = dat;
        if (mode == 2) dy[yb + 8 * n + 1 + s] = dat;
        Gn = G; vn = vt; wn = wt; an = at;
        kc = kp; nc = np_;
    }
}
"""

_lib2 = {}


def _get_lib2(dtype):
    if dtype not in _lib2:
        tin = {torch.float32: 'float', torch.bfloat16: 'bfloat',
               torch.float16: 'half'}[dtype]
        _lib2[dtype] = torch.mps.compile_shader(MSL2_TMPL.replace('TIN', tin))
    return _lib2[dtype]


_MODES = {'none': 0, 'fixed': 1, 'gated': 2}


def hmem_fused_reference(y, L, n, mode, knorm=True):
    """PyTorch reference of the fused v2 op (same math, fp32 inside).
    knorm=False: the key channels are used as given (the caller has
    already normalized them, e.g. model.hmem_key_norm='global')."""
    yf = y.float()
    k = yf[..., :4 * n].reshape(*y.shape[:-1], n, 4)
    if knorm:
        k = torch.nn.functional.normalize(k, dim=-1)
    v = yf[..., 4 * n:8 * n].reshape(*y.shape[:-1], n, 4)
    w = torch.sigmoid(yf[..., 8 * n])
    if mode == 'none':
        a = torch.ones_like(k[..., 0])
    elif mode == 'fixed':
        a = torch.sigmoid(L.float()).expand(k.shape[:3])
    else:
        a = torch.sigmoid(yf[..., 8 * n + 1:9 * n + 1] + L.float())
    return hmem_core_reference(k, v, w, a)


class HmemFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, L, n, mode, knorm=True):
        B, T, C = y.shape
        y = y.contiguous()
        Lf = L.float().contiguous()
        lib = _get_lib2(y.dtype)
        r = torch.empty(B, T, n, 4, device=y.device, dtype=torch.float32)
        M = torch.empty_like(r)
        md = _MODES[mode]
        kn = int(bool(knorm))
        lib.hmem2_fwd(y, Lf, r, M, B, T, n, C, md, kn, threads=B * n)
        ctx.save_for_backward(y, Lf, M)
        ctx.n, ctx.md, ctx.L_dtype, ctx.kn = n, md, L.dtype, kn
        return r

    @staticmethod
    def backward(ctx, g):
        y, Lf, M = ctx.saved_tensors
        n, md = ctx.n, ctx.md
        B, T, C = y.shape
        lib = _get_lib2(y.dtype)
        dy = torch.zeros(B, T, C, device=y.device, dtype=torch.float32)
        dwp = torch.empty(B, T, n, device=y.device, dtype=torch.float32)
        dap = torch.empty_like(dwp)
        lib.hmem2_bwd(y, Lf, M, g.float().contiguous(), dy, dwp, dap,
                      B, T, n, C, md, ctx.kn, threads=B * n)
        dy[..., 8 * n] = dwp.sum(-1)
        dL = dap.sum((0, 1)).to(ctx.L_dtype) if md > 0 else None
        return dy.to(y.dtype), dL, None, None, None


def hmem_fused(y, L, n, mode, knorm=True):
    """Holographic memory straight from the raw projection y (see MSL2_TMPL
    for the channel layout). Returns r [B, T, n, 4] fp32. L: per-slot decay
    logits [n] (ignored for mode 'none')."""
    if y.device.type == 'mps' and kernel_available():
        if L is None:
            L = y.new_zeros(n, dtype=torch.float32)
        return HmemFused.apply(y, L, n, mode, knorm)
    return hmem_fused_reference(y, L, n, mode, knorm)


def hmem_fused_qk_reference(y, q_raw, L, n, mode, knorm=True):
    """PyTorch reference for separate query q_raw [B, T, 4n] vs write-key
    in y [B, T, C] (same write/decay law, unbind with conj(q_t))."""
    from .model import quat_mul, quat_mul_conj_a, _decay_scan
    yf = y.float()
    qf = q_raw.float().reshape(*y.shape[:-1], n, 4)
    k = yf[..., :4 * n].reshape(*y.shape[:-1], n, 4)
    if knorm:
        k = torch.nn.functional.normalize(k, dim=-1)
        q = torch.nn.functional.normalize(qf, dim=-1)
    else:
        q = qf
    v = yf[..., 4 * n:8 * n].reshape(*y.shape[:-1], n, 4)
    w = torch.sigmoid(yf[..., 8 * n])
    if mode == 'none':
        a = torch.ones_like(k[..., 0])
    elif mode == 'fixed':
        a = torch.sigmoid(L.float()).expand(k.shape[:3])
    else:
        a = torch.sigmoid(yf[..., 8 * n + 1:9 * n + 1] + L.float())
    kprev = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1)
    bind = quat_mul(kprev, v) * w[:, :, None, None]
    M = bind.cumsum(1) if mode == 'none' else _decay_scan(a.unsqueeze(-1), bind)
    return quat_mul_conj_a(q, M)


class HmemFusedQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, q_raw, L, n, mode, knorm=True):
        B, T, C = y.shape
        y = y.contiguous()
        q_raw = q_raw.contiguous()
        assert q_raw.dtype == y.dtype and q_raw.shape == (B, T, 4 * n)
        Lf = L.float().contiguous()
        lib = _get_lib2(y.dtype)
        r = torch.empty(B, T, n, 4, device=y.device, dtype=torch.float32)
        M = torch.empty_like(r)
        md = _MODES[mode]
        kn = int(bool(knorm))
        lib.hmem2_qk_fwd(y, q_raw, Lf, r, M, B, T, n, C, md, kn, threads=B * n)
        ctx.save_for_backward(y, q_raw, Lf, M)
        ctx.n, ctx.md, ctx.L_dtype, ctx.kn = n, md, L.dtype, kn
        return r

    @staticmethod
    def backward(ctx, g):
        y, q_raw, Lf, M = ctx.saved_tensors
        n, md = ctx.n, ctx.md
        B, T, C = y.shape
        lib = _get_lib2(y.dtype)
        dy = torch.zeros(B, T, C, device=y.device, dtype=torch.float32)
        dq = torch.zeros(B, T, 4 * n, device=y.device, dtype=torch.float32)
        dwp = torch.empty(B, T, n, device=y.device, dtype=torch.float32)
        dap = torch.empty_like(dwp)
        lib.hmem2_qk_bwd(y, q_raw, Lf, M, g.float().contiguous(), dy, dq,
                         dwp, dap, B, T, n, C, md, ctx.kn, threads=B * n)
        dy[..., 8 * n] = dwp.sum(-1)
        dL = dap.sum((0, 1)).to(ctx.L_dtype) if md > 0 else None
        return dy.to(y.dtype), dq.to(q_raw.dtype), dL, None, None, None


def hmem_fused_qk(y, q_raw, L, n, mode, knorm=True):
    """Holographic memory with separate query q_raw [B, T, 4n] on MPS."""
    if y.device.type == 'mps' and kernel_available():
        if L is None:
            L = y.new_zeros(n, dtype=torch.float32)
        return HmemFusedQK.apply(y, q_raw, L, n, mode, knorm)
    return hmem_fused_qk_reference(y, q_raw, L, n, mode, knorm)


# ---------------------------------------------------------------------------
# Causal depthwise short convolution with residual (model.hmem_conv):
#     out[b,t,c] = y[b,t,c] + sum_{j<K} w[c,j] * y[b,t-j,c]   (y_{<0} = 0)
# fp32 accumulation, output in y's dtype. Backward:
#     dy[b,t,c] = g[b,t,c] + sum_j w[c,j] * g[b,t+j,c]
#     dw[c,j]   = sum_{b,t} g[b,t,c] * y[b,t-j,c]   (per-chunk partials)
# ---------------------------------------------------------------------------
MSL_CONV_TMPL = r"""
#include <metal_stdlib>
using namespace metal;
typedef TIN tin;

kernel void dwconv_fwd(
    device const tin*   y   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device tin*         o   [[buffer(2)]],
    constant uint&      T   [[buffer(3)]],
    constant uint&      C   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    constant uint&      N   [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= N) return;
    uint c = i % C, t = (i / C) % T;
    float acc = float(y[i]);
    for (uint j = 0; j < K && j <= t; ++j)
        acc += w[c * K + j] * float(y[i - j * C]);
    o[i] = tin(acc);
}

kernel void dwconv_bwd_x(
    device const float* g   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       dy  [[buffer(2)]],
    constant uint&      T   [[buffer(3)]],
    constant uint&      C   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    constant uint&      N   [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= N) return;
    uint c = i % C, t = (i / C) % T;
    float acc = g[i];
    for (uint j = 0; j < K && t + j < T; ++j)
        acc += w[c * K + j] * g[i + j * C];
    dy[i] = acc;
}

// one thread per (chunk p, channel c): rows [p*R, (p+1)*R) of the B*T rows
kernel void dwconv_bwd_w(
    device const tin*   y   [[buffer(0)]],
    device const float* g   [[buffer(1)]],
    device float*       dwp [[buffer(2)]],
    constant uint&      T   [[buffer(3)]],
    constant uint&      C   [[buffer(4)]],
    constant uint&      K   [[buffer(5)]],
    constant uint&      NR  [[buffer(6)]],
    constant uint&      R   [[buffer(7)]],
    constant uint&      P   [[buffer(8)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= P * C) return;
    uint c = i % C, p = i / C;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint r1 = min(NR, (p + 1) * R);
    for (uint row = p * R; row < r1; ++row) {
        uint t = row % T;
        float gv = g[row * C + c];
        for (uint j = 0; j < K && j <= t; ++j)
            acc[j] += gv * float(y[(row - j) * C + c]);
    }
    for (uint j = 0; j < K; ++j) dwp[(p * C + c) * K + j] = acc[j];
}
"""

_libc = {}


def _get_libc(dtype):
    if dtype not in _libc:
        tin = {torch.float32: 'float', torch.bfloat16: 'bfloat',
               torch.float16: 'half'}[dtype]
        _libc[dtype] = torch.mps.compile_shader(MSL_CONV_TMPL.replace('TIN', tin))
    return _libc[dtype]


def causal_dwconv_reference(y, w):
    """y [B, T, C], w [C, K] -> y + causal depthwise conv (fp32 inside).
    out[t] = y[t] + sum_j w[:, j] * y[t - j]. One grouped conv1d, so
    autograd keeps a single copy of the input (the earlier K-term loop
    kept ~2K stream-sized fp32 temporaries per layer)."""
    import torch.nn.functional as F
    K = w.shape[1]
    with torch.autocast(device_type=y.device.type, enabled=False):
        yf = y.float().transpose(1, 2)                         # [B, C, T]
        ker = w.float().flip(1).unsqueeze(1)                   # [C, 1, K]
        out = yf + F.conv1d(F.pad(yf, (K - 1, 0)), ker, groups=w.shape[0])
    return out.transpose(1, 2).to(y.dtype)


def causal_running_mean(x, half_life):
    """x [B, T, C] -> exponentially weighted running mean over the past,
        m[t] = sum_{s<=t} a^(t-s) x[s] / sum_{s<=t} a^(t-s),  a = 2^(-1/half_life)
    (so m[0] = x[0]). Fixed weights, content-independent. Computed with a
    cumulative sum of x[s] * a^(-s), in chunks short enough that a^(-s)
    stays below 2^30, with the running numerator carried across chunks
    (fp32 inside)."""
    import math
    a = 2.0 ** (-1.0 / float(half_life))
    B, T, C = x.shape
    L = max(1, int(30 * float(half_life)))
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        out = []
        carry = None
        den0 = 0.0
        for s in range(0, T, L):
            xc = xf[:, s:s + L]
            n = xc.shape[1]
            j = torch.arange(n, dtype=torch.float64)
            p = torch.pow(torch.tensor(a, dtype=torch.float64), j)   # a^j
            den = (1 - a * p) / (1 - a) + a * p * den0
            pd = p.float().to(x.device).view(1, n, 1)
            num = torch.cumsum(xc / pd, dim=1) * pd
            if carry is not None:
                num = num + (a * pd) * carry
            out.append(num / den.float().to(x.device).view(1, n, 1))
            carry = num[:, -1:]
            den0 = float(den[-1])
        m = out[0] if len(out) == 1 else torch.cat(out, dim=1)
    return m.to(x.dtype)


class CausalDWConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, w):
        B, T, C = y.shape
        K = w.shape[1]
        assert K <= 8
        y = y.contiguous()
        wf = w.float().contiguous()
        o = torch.empty_like(y)
        _get_libc(y.dtype).dwconv_fwd(y, wf, o, T, C, K, y.numel(),
                                      threads=y.numel())
        ctx.save_for_backward(y, wf)
        ctx.w_dtype = w.dtype
        return o

    @staticmethod
    def backward(ctx, g):
        y, wf = ctx.saved_tensors
        B, T, C = y.shape
        K = wf.shape[1]
        lib = _get_libc(y.dtype)
        gf = g.float().contiguous()
        dy = torch.empty_like(gf)
        lib.dwconv_bwd_x(gf, wf, dy, T, C, K, gf.numel(), threads=gf.numel())
        NR = B * T
        R = 128
        P = (NR + R - 1) // R
        dwp = torch.empty(P, C, K, device=y.device, dtype=torch.float32)
        lib.dwconv_bwd_w(y, gf, dwp, T, C, K, NR, R, P, threads=P * C)
        return dy.to(y.dtype), dwp.sum(0).to(ctx.w_dtype)


def causal_dwconv(y, w):
    if y.device.type == 'mps' and kernel_available():
        return CausalDWConv.apply(y, w)
    return causal_dwconv_reference(y, w)


# ---------------------------------------------------------------------------
# Small-block selective-erase Gated Delta-Rule memory (hmem_rule='gdelta'):
# Row-parallel SIMD Metal kernel: P threads per (batch b, head h) where each
# thread owns row `row` of state S [P, P] and gradient G [P, P], using
# simd_shuffle_xor across PP lanes (PP in {4, 8, 16, 32} | 32).
# Checkpointed every CKPT=16 steps to keep saved memory O((T/16)*B*H*P^2).
# Recurrence (S_{-1} = 0, k_{-1} = 0):
#     S_dec = a_t * S_{t-1}
#     v_hat = S_dec @ k_{t-1}
#     err   = v_t - v_hat
#     S_t   = S_dec + (bt_t * err) @ k_{t-1}^T
#     r_t   = S_t @ q_t   (where q_t == k_t in tied gdelta_core)
# ---------------------------------------------------------------------------
MSL_GDELTA_ROW_TMPL = r"""
#include <metal_stdlib>
using namespace metal;

#define PP {P}
#define CKPT 16

inline float warp_sum_pp(float val) {
    for (ushort offset = PP / 2; offset > 0; offset >>= 1) {
        val += simd_shuffle_xor(val, offset);
    }
    return val;
}

kernel void gdelta_row_fwd(
    device const float* k   [[buffer(0)]],
    device const float* v   [[buffer(1)]],
    device const float* a   [[buffer(2)]],
    device const float* bt  [[buffer(3)]],
    device float*       r   [[buffer(4)]],
    device float*       Sck [[buffer(5)]],
    constant uint&      B   [[buffer(6)]],
    constant uint&      T   [[buffer(7)]],
    constant uint&      H   [[buffer(8)]],
    constant uint&      nck [[buffer(9)]],
    constant uint&      kda [[buffer(10)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * H * PP) return;
    uint bh = tid / PP, row = tid % PP;
    uint b = bh / H, h = bh % H;

    float S_row[PP];
    float kp[PP];
    for (uint col = 0; col < PP; ++col) {
        S_row[col] = 0.0f;
        kp[col] = 0.0f;
    }

    for (uint t = 0; t < T; ++t) {
        if ((t % CKPT) == 0) {
            uint ck = t / CKPT;
            uint base_ck = ((b * nck + ck) * H + h) * (PP * PP) + row * PP;
            for (uint col = 0; col < PP; ++col) Sck[base_ck + col] = S_row[col];
        }
        uint bth = (b * T + t) * H + h;
        uint base_p = bth * PP;
        float at = (kda != 0) ? 0.0f : a[bth];
        float bet = bt[bth];
        float vt_r = v[base_p + row];

        float vh = 0.0f;
        for (uint col = 0; col < PP; ++col) {
            float ac = (kda != 0) ? a[base_p + col] : at;
            float sv = ac * S_row[col];
            S_row[col] = sv;
            vh += sv * kp[col];
        }
        float be = bet * (vt_r - vh);
        float r_r = 0.0f;
        for (uint col = 0; col < PP; ++col) {
            float sv = S_row[col] + be * kp[col];
            S_row[col] = sv;
            float kt_c = k[base_p + col];
            r_r += sv * kt_c;
            kp[col] = kt_c;
        }
        r[base_p + row] = r_r;
    }
}

kernel void gdelta_row_bwd(
    device const float* k   [[buffer(0)]],
    device const float* v   [[buffer(1)]],
    device const float* a   [[buffer(2)]],
    device const float* bt  [[buffer(3)]],
    device const float* Sck [[buffer(4)]],
    device const float* g   [[buffer(5)]],
    device float*       Sbuf[[buffer(6)]],
    device float*       dk  [[buffer(7)]],
    device float*       dv  [[buffer(8)]],
    device float*       da  [[buffer(9)]],
    device float*       dbt [[buffer(10)]],
    constant uint&      B   [[buffer(11)]],
    constant uint&      T   [[buffer(12)]],
    constant uint&      H   [[buffer(13)]],
    constant uint&      nck [[buffer(14)]],
    constant uint&      kda [[buffer(15)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * H * PP) return;
    uint bh = tid / PP, row = tid % PP;
    uint b = bh / H, h = bh % H;

    float G_row[PP];
    for (uint col = 0; col < PP; ++col) G_row[col] = 0.0f;
    float dk_next_self = 0.0f;

    for (int ck = int(nck) - 1; ck >= 0; --ck) {
        uint t0 = uint(ck) * CKPT;
        uint t1 = min(T, t0 + CKPT);

        float S_row[PP];
        uint base_ck = ((b * nck + uint(ck)) * H + h) * (PP * PP) + row * PP;
        for (uint col = 0; col < PP; ++col) S_row[col] = Sck[base_ck + col];

        float kp[PP];
        if (t0 > 0) {
            uint bp = ((b * T + t0 - 1) * H + h) * PP;
            for (uint col = 0; col < PP; ++col) kp[col] = k[bp + col];
        } else {
            for (uint col = 0; col < PP; ++col) kp[col] = 0.0f;
        }

        for (uint t = t0; t < t1; ++t) {
            uint slot = t - t0;
            uint sb_row = (bh * CKPT + slot) * (PP * PP) + row * PP;
            for (uint col = 0; col < PP; ++col) Sbuf[sb_row + col] = S_row[col];
            uint bth = (b * T + t) * H + h;
            uint base_p = bth * PP;
            float at = (kda != 0) ? 0.0f : a[bth];
            float bet = bt[bth];
            float vt_r = v[base_p + row];

            float vh = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                float sv = ac * S_row[col];
                S_row[col] = sv;
                vh += sv * kp[col];
            }
            float be = bet * (vt_r - vh);
            for (uint col = 0; col < PP; ++col) {
                S_row[col] += be * kp[col];
                kp[col] = k[base_p + col];
            }
        }

        for (int ti = int(t1) - 1; ti >= int(t0); --ti) {
            uint t = uint(ti);
            uint slot = t - t0;
            uint sb_row = (bh * CKPT + slot) * (PP * PP) + row * PP;
            uint bth = (b * T + t) * H + h;
            uint base_p = bth * PP;

            float vt_r = v[base_p + row];
            float gt_r = g[base_p + row];
            float at = (kda != 0) ? 0.0f : a[bth];
            float bet = bt[bth];

            float pt[PP];
            if (t > 0) {
                uint bp = ((b * T + t - 1) * H + h) * PP;
                for (uint col = 0; col < PP; ++col) pt[col] = k[bp + col];
            } else {
                for (uint col = 0; col < PP; ++col) pt[col] = 0.0f;
            }

            float sdec_r = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                sdec_r += ac * Sbuf[sb_row + col] * pt[col];
            }
            float er = vt_r - sdec_r;
            float be = bet * er;

            for (uint col = 0; col < PP; ++col) {
                float kt_c = k[base_p + col];
                G_row[col] += gt_r * kt_c;
                float ac = (kda != 0) ? a[base_p + col] : at;
                float st_rc = ac * Sbuf[sb_row + col] + be * pt[col];
                float dk_col = warp_sum_pp(st_rc * gt_r);
                if (row == col) dk[base_p + col] = dk_col + dk_next_self;
            }

            float ur = 0.0f;
            for (uint col = 0; col < PP; ++col) ur += G_row[col] * pt[col];
            dv[base_p + row] = bet * ur;
            float d_bet = warp_sum_pp(ur * er);
            if (row == 0) dbt[bth] = d_bet;

            float bu = bet * ur;
            float d_a_row = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                float sprev = Sbuf[sb_row + col];
                float g_rc = G_row[col];
                float dk_c = warp_sum_pp(bet * g_rc * er - ac * bu * sprev);
                if (row == col) dk_next_self = dk_c;
                float g_mod = g_rc - bu * pt[col];
                if (kda != 0) {
                    float d_a_c = warp_sum_pp(g_mod * sprev);
                    if (row == col) da[base_p + col] = d_a_c;
                } else {
                    d_a_row += g_mod * sprev;
                }
                G_row[col] = ac * g_mod;
            }
            if (kda == 0) {
                float d_a = warp_sum_pp(d_a_row);
                if (row == 0) da[bth] = d_a;
            }
        }
    }
}

kernel void gdelta_qk_fwd(
    device const float* k   [[buffer(0)]],
    device const float* q   [[buffer(1)]],
    device const float* v   [[buffer(2)]],
    device const float* a   [[buffer(3)]],
    device const float* bt  [[buffer(4)]],
    device float*       r   [[buffer(5)]],
    device float*       Sck [[buffer(6)]],
    constant uint&      B   [[buffer(7)]],
    constant uint&      T   [[buffer(8)]],
    constant uint&      H   [[buffer(9)]],
    constant uint&      nck [[buffer(10)]],
    constant uint&      kda [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * H * PP) return;
    uint bh = tid / PP, row = tid % PP;
    uint b = bh / H, h = bh % H;

    float S_row[PP];
    float kp[PP];
    for (uint col = 0; col < PP; ++col) {
        S_row[col] = 0.0f;
        kp[col] = 0.0f;
    }

    for (uint t = 0; t < T; ++t) {
        if ((t % CKPT) == 0) {
            uint ck = t / CKPT;
            uint base_ck = ((b * nck + ck) * H + h) * (PP * PP) + row * PP;
            for (uint col = 0; col < PP; ++col) Sck[base_ck + col] = S_row[col];
        }
        uint bth = (b * T + t) * H + h;
        uint base_p = bth * PP;
        float at = (kda != 0) ? 0.0f : a[bth];
        float bet = bt[bth];
        float vt_r = v[base_p + row];

        float vh = 0.0f;
        for (uint col = 0; col < PP; ++col) {
            float ac = (kda != 0) ? a[base_p + col] : at;
            float sv = ac * S_row[col];
            S_row[col] = sv;
            vh += sv * kp[col];
        }
        float be = bet * (vt_r - vh);
        float r_r = 0.0f;
        for (uint col = 0; col < PP; ++col) {
            float sv = S_row[col] + be * kp[col];
            S_row[col] = sv;
            r_r += sv * q[base_p + col];
            kp[col] = k[base_p + col];
        }
        r[base_p + row] = r_r;
    }
}

kernel void gdelta_qk_bwd(
    device const float* k   [[buffer(0)]],
    device const float* q   [[buffer(1)]],
    device const float* v   [[buffer(2)]],
    device const float* a   [[buffer(3)]],
    device const float* bt  [[buffer(4)]],
    device const float* Sck [[buffer(5)]],
    device const float* g   [[buffer(6)]],
    device float*       Sbuf[[buffer(7)]],
    device float*       dk  [[buffer(8)]],
    device float*       dq  [[buffer(9)]],
    device float*       dv  [[buffer(10)]],
    device float*       da  [[buffer(11)]],
    device float*       dbt [[buffer(12)]],
    constant uint&      B   [[buffer(13)]],
    constant uint&      T   [[buffer(14)]],
    constant uint&      H   [[buffer(15)]],
    constant uint&      nck [[buffer(16)]],
    constant uint&      kda [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * H * PP) return;
    uint bh = tid / PP, row = tid % PP;
    uint b = bh / H, h = bh % H;

    float G_row[PP];
    for (uint col = 0; col < PP; ++col) G_row[col] = 0.0f;
    float dk_next_self = 0.0f;

    for (int ck = int(nck) - 1; ck >= 0; --ck) {
        uint t0 = uint(ck) * CKPT;
        uint t1 = min(T, t0 + CKPT);

        float S_row[PP];
        uint base_ck = ((b * nck + uint(ck)) * H + h) * (PP * PP) + row * PP;
        for (uint col = 0; col < PP; ++col) S_row[col] = Sck[base_ck + col];

        float kp[PP];
        if (t0 > 0) {
            uint bp = ((b * T + t0 - 1) * H + h) * PP;
            for (uint col = 0; col < PP; ++col) kp[col] = k[bp + col];
        } else {
            for (uint col = 0; col < PP; ++col) kp[col] = 0.0f;
        }

        for (uint t = t0; t < t1; ++t) {
            uint slot = t - t0;
            uint sb_row = (bh * CKPT + slot) * (PP * PP) + row * PP;
            for (uint col = 0; col < PP; ++col) Sbuf[sb_row + col] = S_row[col];
            uint bth = (b * T + t) * H + h;
            uint base_p = bth * PP;
            float at = (kda != 0) ? 0.0f : a[bth];
            float bet = bt[bth];
            float vt_r = v[base_p + row];

            float vh = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                float sv = ac * S_row[col];
                S_row[col] = sv;
                vh += sv * kp[col];
            }
            float be = bet * (vt_r - vh);
            for (uint col = 0; col < PP; ++col) {
                S_row[col] += be * kp[col];
                kp[col] = k[base_p + col];
            }
        }

        for (int ti = int(t1) - 1; ti >= int(t0); --ti) {
            uint t = uint(ti);
            uint slot = t - t0;
            uint sb_row = (bh * CKPT + slot) * (PP * PP) + row * PP;
            uint bth = (b * T + t) * H + h;
            uint base_p = bth * PP;

            float vt_r = v[base_p + row];
            float gt_r = g[base_p + row];
            float at = (kda != 0) ? 0.0f : a[bth];
            float bet = bt[bth];

            float pt[PP];
            if (t > 0) {
                uint bp = ((b * T + t - 1) * H + h) * PP;
                for (uint col = 0; col < PP; ++col) pt[col] = k[bp + col];
            } else {
                for (uint col = 0; col < PP; ++col) pt[col] = 0.0f;
            }

            float sdec_r = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                sdec_r += ac * Sbuf[sb_row + col] * pt[col];
            }
            float er = vt_r - sdec_r;
            float be = bet * er;

            dk[base_p + row] = dk_next_self;

            for (uint col = 0; col < PP; ++col) {
                float qt_c = q[base_p + col];
                G_row[col] += gt_r * qt_c;
                float ac = (kda != 0) ? a[base_p + col] : at;
                float st_rc = ac * Sbuf[sb_row + col] + be * pt[col];
                float dq_col = warp_sum_pp(st_rc * gt_r);
                if (row == col) dq[base_p + col] = dq_col;
            }

            float ur = 0.0f;
            for (uint col = 0; col < PP; ++col) ur += G_row[col] * pt[col];
            dv[base_p + row] = bet * ur;
            float d_bet = warp_sum_pp(ur * er);
            if (row == 0) dbt[bth] = d_bet;

            float bu = bet * ur;
            float d_a_row = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                float sprev = Sbuf[sb_row + col];
                float g_rc = G_row[col];
                float dk_c = warp_sum_pp(bet * g_rc * er - ac * bu * sprev);
                if (row == col) dk_next_self = dk_c;
                float g_mod = g_rc - bu * pt[col];
                if (kda != 0) {
                    float d_a_c = warp_sum_pp(g_mod * sprev);
                    if (row == col) da[base_p + col] = d_a_c;
                } else {
                    d_a_row += g_mod * sprev;
                }
                G_row[col] = ac * g_mod;
            }
            if (kda == 0) {
                float d_a = warp_sum_pp(d_a_row);
                if (row == 0) da[bth] = d_a;
            }
        }
    }
}

kernel void gdelta_qkv_fwd(
    device const float* k   [[buffer(0)]],
    device const float* q   [[buffer(1)]],
    device const float* v   [[buffer(2)]],
    device const float* a   [[buffer(3)]],
    device const float* bt  [[buffer(4)]],
    device float*       r   [[buffer(5)]],
    device float*       Sck [[buffer(6)]],
    constant uint&      B   [[buffer(7)]],
    constant uint&      T   [[buffer(8)]],
    constant uint&      H   [[buffer(9)]],
    constant uint&      nck [[buffer(10)]],
    constant uint&      kda [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * H * PP) return;
    uint bh = tid / PP, row = tid % PP;
    uint b = bh / H, h = bh % H;

    float S_row[PP];
    for (uint col = 0; col < PP; ++col) {
        S_row[col] = 0.0f;
    }

    for (uint t = 0; t < T; ++t) {
        if ((t % CKPT) == 0) {
            uint ck = t / CKPT;
            uint base_ck = ((b * nck + ck) * H + h) * (PP * PP) + row * PP;
            for (uint col = 0; col < PP; ++col) Sck[base_ck + col] = S_row[col];
        }
        uint bth = (b * T + t) * H + h;
        uint base_p = bth * PP;
        float at = (kda != 0) ? 0.0f : a[bth];
        float bet = bt[bth];
        float vt_r = v[base_p + row];

        float vh = 0.0f;
        for (uint col = 0; col < PP; ++col) {
            float ac = (kda != 0) ? a[base_p + col] : at;
            float sv = ac * S_row[col];
            S_row[col] = sv;
            vh += sv * k[base_p + col];
        }
        float be = bet * (vt_r - vh);
        float r_r = 0.0f;
        for (uint col = 0; col < PP; ++col) {
            float sv = S_row[col] + be * k[base_p + col];
            S_row[col] = sv;
            r_r += sv * q[base_p + col];
        }
        r[base_p + row] = r_r;
    }
}

kernel void gdelta_qkv_bwd(
    device const float* k   [[buffer(0)]],
    device const float* q   [[buffer(1)]],
    device const float* v   [[buffer(2)]],
    device const float* a   [[buffer(3)]],
    device const float* bt  [[buffer(4)]],
    device const float* Sck [[buffer(5)]],
    device const float* g   [[buffer(6)]],
    device float*       Sbuf[[buffer(7)]],
    device float*       dk  [[buffer(8)]],
    device float*       dq  [[buffer(9)]],
    device float*       dv  [[buffer(10)]],
    device float*       da  [[buffer(11)]],
    device float*       dbt [[buffer(12)]],
    constant uint&      B   [[buffer(13)]],
    constant uint&      T   [[buffer(14)]],
    constant uint&      H   [[buffer(15)]],
    constant uint&      nck [[buffer(16)]],
    constant uint&      kda [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= B * H * PP) return;
    uint bh = tid / PP, row = tid % PP;
    uint b = bh / H, h = bh % H;

    float G_row[PP];
    for (uint col = 0; col < PP; ++col) G_row[col] = 0.0f;

    for (int ck = int(nck) - 1; ck >= 0; --ck) {
        uint t0 = uint(ck) * CKPT;
        uint t1 = min(T, t0 + CKPT);

        float S_row[PP];
        uint base_ck = ((b * nck + uint(ck)) * H + h) * (PP * PP) + row * PP;
        for (uint col = 0; col < PP; ++col) S_row[col] = Sck[base_ck + col];

        for (uint t = t0; t < t1; ++t) {
            uint slot = t - t0;
            uint sb_row = (bh * CKPT + slot) * (PP * PP) + row * PP;
            for (uint col = 0; col < PP; ++col) Sbuf[sb_row + col] = S_row[col];
            uint bth = (b * T + t) * H + h;
            uint base_p = bth * PP;
            float at = (kda != 0) ? 0.0f : a[bth];
            float bet = bt[bth];
            float vt_r = v[base_p + row];

            float vh = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                float sv = ac * S_row[col];
                S_row[col] = sv;
                vh += sv * k[base_p + col];
            }
            float be = bet * (vt_r - vh);
            for (uint col = 0; col < PP; ++col) {
                S_row[col] += be * k[base_p + col];
            }
        }

        for (int ti = int(t1) - 1; ti >= int(t0); --ti) {
            uint t = uint(ti);
            uint slot = t - t0;
            uint sb_row = (bh * CKPT + slot) * (PP * PP) + row * PP;
            uint bth = (b * T + t) * H + h;
            uint base_p = bth * PP;

            float vt_r = v[base_p + row];
            float gt_r = g[base_p + row];
            float at = (kda != 0) ? 0.0f : a[bth];
            float bet = bt[bth];

            float pt[PP];
            for (uint col = 0; col < PP; ++col) pt[col] = k[base_p + col];

            float sdec_r = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                sdec_r += ac * Sbuf[sb_row + col] * pt[col];
            }
            float er = vt_r - sdec_r;
            float be = bet * er;

            for (uint col = 0; col < PP; ++col) {
                float qt_c = q[base_p + col];
                G_row[col] += gt_r * qt_c;
                float ac = (kda != 0) ? a[base_p + col] : at;
                float st_rc = ac * Sbuf[sb_row + col] + be * pt[col];
                float dq_col = warp_sum_pp(st_rc * gt_r);
                if (row == col) dq[base_p + col] = dq_col;
            }

            float ur = 0.0f;
            for (uint col = 0; col < PP; ++col) ur += G_row[col] * pt[col];
            dv[base_p + row] = bet * ur;
            float d_bet = warp_sum_pp(ur * er);
            if (row == 0) dbt[bth] = d_bet;

            float bu = bet * ur;
            float d_a_row = 0.0f;
            for (uint col = 0; col < PP; ++col) {
                float ac = (kda != 0) ? a[base_p + col] : at;
                float sprev = Sbuf[sb_row + col];
                float g_rc = G_row[col];
                float dk_c = warp_sum_pp(bet * g_rc * er - ac * bu * sprev);
                if (row == col) dk[base_p + col] = dk_c;
                float g_mod = g_rc - bu * pt[col];
                if (kda != 0) {
                    float d_a_c = warp_sum_pp(g_mod * sprev);
                    if (row == col) da[base_p + col] = d_a_c;
                } else {
                    d_a_row += g_mod * sprev;
                }
                G_row[col] = ac * g_mod;
            }
            if (kda == 0) {
                float d_a = warp_sum_pp(d_a_row);
                if (row == 0) da[bth] = d_a;
            }
        }
    }
}
"""

_lib_gd = {}
GDELTA_SUPPORTED_P = (4, 8, 16, 32)


def _get_lib_gd(P):
    assert P in GDELTA_SUPPORTED_P, f"gdelta Metal kernel supports P in {GDELTA_SUPPORTED_P}, got {P}"
    if P not in _lib_gd:
        _lib_gd[P] = torch.mps.compile_shader(
            MSL_GDELTA_ROW_TMPL.replace('{P}', str(P)))
    return _lib_gd[P]


def gdelta_reference(k, v, a, bt):
    """PyTorch fp32 reference for small-block selective-erase gated delta rule.
    k, v: [B, T, H, P]; a: [B, T, H] or [B, T, H, P]; bt: [B, T, H]. Returns r: [B, T, H, P]."""
    k, v, a, bt = (x.float() for x in (k, v, a, bt))
    B, T, H, P = k.shape
    S = k.new_zeros(B, H, P, P)
    kp = k.new_zeros(B, H, P)
    rs = []
    for t in range(T):
        kt, vt, at, bet = k[:, t], v[:, t], a[:, t], bt[:, t]
        Sd = (at[..., None, :] if at.dim() == 3 else at[..., None, None]) * S
        vh = torch.einsum('bhij,bhj->bhi', Sd, kp)
        S = Sd + (bet[..., None] * (vt - vh)).unsqueeze(-1) * kp.unsqueeze(-2)
        rs.append(torch.einsum('bhij,bhj->bhi', S, kt))
        kp = kt
    return torch.stack(rs, dim=1)


def gdelta_qk_reference(k, q, v, a, bt):
    """PyTorch fp32 reference for decoupled write-key k / read-query q gated delta rule.
    k, q, v: [B, T, H, P]; a: [B, T, H] or [B, T, H, P]; bt: [B, T, H]. Returns r: [B, T, H, P]."""
    k, q, v, a, bt = (x.float() for x in (k, q, v, a, bt))
    B, T, H, P = k.shape
    S = k.new_zeros(B, H, P, P)
    kp = k.new_zeros(B, H, P)
    rs = []
    for t in range(T):
        kt, qt, vt, at, bet = k[:, t], q[:, t], v[:, t], a[:, t], bt[:, t]
        Sd = (at[..., None, :] if at.dim() == 3 else at[..., None, None]) * S
        vh = torch.einsum('bhij,bhj->bhi', Sd, kp)
        S = Sd + (bet[..., None] * (vt - vh)).unsqueeze(-1) * kp.unsqueeze(-2)
        rs.append(torch.einsum('bhij,bhj->bhi', S, qt))
        kp = kt
    return torch.stack(rs, dim=1)


class GDeltaCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, a, bt):
        B, T, H, P = k.shape
        k, v, a, bt = (x.float().contiguous() for x in (k, v, a, bt))
        kda = int(a.dim() == 4)
        nck = max(1, (T + 15) // 16)
        r = torch.empty_like(k)
        Sck = torch.empty(B, nck, H, P, P, device=k.device, dtype=torch.float32)
        if T > 0:
            _get_lib_gd(P).gdelta_row_fwd(
                k, v, a, bt, r, Sck, B, T, H, nck, kda,
                threads=B * H * P, group_size=256)
        ctx.save_for_backward(k, v, a, bt, Sck)
        return r

    @staticmethod
    def backward(ctx, g):
        k, v, a, bt, Sck = ctx.saved_tensors
        B, T, H, P = k.shape
        kda = int(a.dim() == 4)
        nck = Sck.shape[1]
        Sbuf = torch.empty(
            B * H, 16, P * P, device=k.device, dtype=torch.float32)
        dk, dv = torch.empty_like(k), torch.empty_like(v)
        da, dbt = torch.empty_like(a), torch.empty_like(bt)
        if T > 0:
            _get_lib_gd(P).gdelta_row_bwd(
                k, v, a, bt, Sck, g.float().contiguous(), Sbuf,
                dk, dv, da, dbt, B, T, H, nck, kda,
                threads=B * H * P, group_size=256)
        return dk, dv, da, dbt


class GDeltaQKCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, q, v, a, bt):
        B, T, H, P = k.shape
        k, q, v, a, bt = (x.float().contiguous() for x in (k, q, v, a, bt))
        kda = int(a.dim() == 4)
        nck = max(1, (T + 15) // 16)
        r = torch.empty_like(k)
        Sck = torch.empty(B, nck, H, P, P, device=k.device, dtype=torch.float32)
        if T > 0:
            _get_lib_gd(P).gdelta_qk_fwd(
                k, q, v, a, bt, r, Sck, B, T, H, nck, kda,
                threads=B * H * P, group_size=256)
        ctx.save_for_backward(k, q, v, a, bt, Sck)
        return r

    @staticmethod
    def backward(ctx, g):
        k, q, v, a, bt, Sck = ctx.saved_tensors
        B, T, H, P = k.shape
        kda = int(a.dim() == 4)
        nck = Sck.shape[1]
        Sbuf = torch.empty(
            B * H, 16, P * P, device=k.device, dtype=torch.float32)
        dk, dq, dv = torch.empty_like(k), torch.empty_like(q), torch.empty_like(v)
        da, dbt = torch.empty_like(a), torch.empty_like(bt)
        if T > 0:
            _get_lib_gd(P).gdelta_qk_bwd(
                k, q, v, a, bt, Sck, g.float().contiguous(), Sbuf,
                dk, dq, dv, da, dbt, B, T, H, nck, kda,
                threads=B * H * P, group_size=256)
        return dk, dq, dv, da, dbt


def gdelta_core(k, v, a, bt, use_triton_v3=False):
    """Fused Gated Delta-Rule core on MPS (Metal) and CUDA (Triton) for P in (4, 8, 16, 32); reference elsewhere."""
    P = k.shape[-1]
    if use_triton_v3 and a.dim() == 3 and P in GDELTA_SUPPORTED_P:
        if k.device.type == 'cuda':
            from .triton_kernel import triton_available, gdelta_triton_v3
            if triton_available():
                return gdelta_triton_v3(k, v, a, bt)
        elif k.device.type == 'cpu':
            from .triton_kernel import gdelta_triton_v3
            return gdelta_triton_v3(k, v, a, bt)
    if k.device.type == 'mps' and kernel_available() and P in GDELTA_SUPPORTED_P:
        return GDeltaCore.apply(k, v, a, bt)
    if k.device.type == 'cuda' and P in GDELTA_SUPPORTED_P:
        from .triton_kernel import triton_available, gdelta_triton
        if triton_available():
            return gdelta_triton(k, v, a, bt)
    return gdelta_reference(k, v, a, bt)


def gdelta_qk_core(k, q, v, a, bt):
    """Decoupled write-key/read-query Gated Delta-Rule core on MPS for P in (4, 8, 16, 32)."""
    P = k.shape[-1]
    if k.device.type == 'mps' and kernel_available() and P in GDELTA_SUPPORTED_P:
        return GDeltaQKCore.apply(k, q, v, a, bt)
    return gdelta_qk_reference(k, q, v, a, bt)


def gdelta_qkv_reference(k, q, v, a, bt):
    """PyTorch fp32 reference for same-step Q != K Gated DeltaNet (writes (k_t, v_t), reads q_t).
    k, q, v: [B, T, H, P]; a: [B, T, H] or [B, T, H, P]; bt: [B, T, H]. Returns r: [B, T, H, P]."""
    k, q, v, a, bt = (x.float() for x in (k, q, v, a, bt))
    B, T, H, P = k.shape
    S = k.new_zeros(B, H, P, P)
    rs = []
    for t in range(T):
        kt, qt, vt, at, bet = k[:, t], q[:, t], v[:, t], a[:, t], bt[:, t]
        Sd = (at[..., None, :] if at.dim() == 3 else at[..., None, None]) * S
        vh = torch.einsum('bhij,bhj->bhi', Sd, kt)
        S = Sd + (bet[..., None] * (vt - vh)).unsqueeze(-1) * kt.unsqueeze(-2)
        rs.append(torch.einsum('bhij,bhj->bhi', S, qt))
    return torch.stack(rs, dim=1)


class GDeltaQKVCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, q, v, a, bt):
        B, T, H, P = k.shape
        k, q, v, a, bt = (x.float().contiguous() for x in (k, q, v, a, bt))
        kda = int(a.dim() == 4)
        nck = max(1, (T + 15) // 16)
        r = torch.empty_like(k)
        Sck = torch.empty(B, nck, H, P, P, device=k.device, dtype=torch.float32)
        if T > 0:
            _get_lib_gd(P).gdelta_qkv_fwd(
                k, q, v, a, bt, r, Sck, B, T, H, nck, kda,
                threads=B * H * P, group_size=256)
        ctx.save_for_backward(k, q, v, a, bt, Sck)
        return r

    @staticmethod
    def backward(ctx, g):
        k, q, v, a, bt, Sck = ctx.saved_tensors
        B, T, H, P = k.shape
        kda = int(a.dim() == 4)
        nck = Sck.shape[1]
        Sbuf = torch.empty(
            B * H, 16, P * P, device=k.device, dtype=torch.float32)
        dk, dq, dv = torch.empty_like(k), torch.empty_like(q), torch.empty_like(v)
        da, dbt = torch.empty_like(a), torch.empty_like(bt)
        if T > 0:
            _get_lib_gd(P).gdelta_qkv_bwd(
                k, q, v, a, bt, Sck, g.float().contiguous(), Sbuf,
                dk, dq, dv, da, dbt, B, T, H, nck, kda,
                threads=B * H * P, group_size=256)
        return dk, dq, dv, da, dbt


def gdelta_qkv_core(k, q, v, a, bt):
    """Same-step Q != K Gated Delta-Rule core on MPS for P in (4, 8, 16, 32)."""
    P = k.shape[-1]
    if k.device.type == 'mps' and kernel_available() and P in GDELTA_SUPPORTED_P:
        return GDeltaQKVCore.apply(k, q, v, a, bt)
    return gdelta_qkv_reference(k, q, v, a, bt)
