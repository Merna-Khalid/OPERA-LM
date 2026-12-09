"""Muon optimizer (Newton-Schulz orthogonalized momentum) for OPERA-LM.

Implements the roadmap's T0.1 arm: Muon for matrix-shaped hidden
parameters, AdamW for the rest, in ONE optimizer (one state_dict, so the
train()/resume machinery is untouched). Groups carry a `use_muon` flag;
non-Muon groups get plain AdamW (weight_decay=0, matching the incumbent
recipe's Adam-equivalent math).

Why this fits OPERA specifically: the per-block 3x3 maps (rot_free:
[L, 3, nb, 3, 3]) are the most literally matrix-shaped parameters in any
sequence model. Newton-Schulz runs BATCHED over the leading dims, so each
block's 3x3 map is orthogonalized individually -- the update respects the
block-diagonal structure rather than flattening through it.

Partition rule (split_muon_params): a parameter goes to Muon iff it is
a matrix (ndim >= 2) and its name contains none of {'emb', 'gate',
'quat', 'theta', 'beta'} -- i.e. embeddings, gates, quaternion rotors,
and gain vectors stay on AdamW, per the standard Muon partitioning
(embeddings and scalar/gain parameters are not orthogonalizable in any
meaningful basis; quaternion rotors are not matrices). 'beta' covers
the T1.4 delta-memory write-strength gate (mem_beta, shape [1, d]):
it is a gate in function, just not named mem_gate, and a (1, d)
"matrix" has nothing to orthogonalize against -- Newton-Schulz on it
degenerates to a unit-norm rescale of the gradient row at the matrix
LR instead of the gate LR.

Reference: Keller Jordan's modded-nanogpt Muon; the 350M linear-
attention bake-off protocol that found Muon dominant across four
recurrent architectures (roadmap Section 3.1).
"""
import torch


def zeropower_via_newtonschulz5(G, steps=5):
    """Batched Newton-Schulz iteration to orthogonalize G: (..., m, n).

    Returns a matrix with (approximately) orthonormal rows (m <= n) or
    columns (m > n), same shape and dtype as G. Quintic coefficients from
    Keller Jordan; the iteration runs in bfloat16 for speed (fp32 matmul
    precision is unnecessary for a 5-step fixed-point polish)."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


def samuon_warmup_weight(t, horizon):
    """w_t of SAMuon's spectral warmup (Wu et al. 2026, arXiv 2608.25990,
    Alg. 1): cosine ramp 0 -> 1 over `horizon` steps, w_0 = 0, so training
    begins as exactly Muon and the head/bulk gap (which only opens over
    the first few hundred steps, their §4.2) is exploited once it exists.
    horizon <= 0 means no warmup (w = 1 from the first step)."""
    import math
    if horizon <= 0:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * min(t / horizon, 1.0)))


def samuon_lite_reshape(o, d, gamma_t, state, iters=5):
    """SAMuon-lite (Wu et al. 2026, Alg. 1 variant #2):

        O_SA = gamma_t * NS(M) - (gamma_t - 1) * u1 v1^T

    Under exact whitening NS(M) = sum_i u_i v_i^T, so the leading
    singular direction of the momentum (the 'volatile head', at the edge
    of stability) keeps Muon's unit scale while every other direction
    (the 'tolerant bulk') is boosted to gamma_t. (u1, v1) come from a few
    power-iteration steps on M, batched over leading dims (rot_free's
    per-block 3x3 maps each get their own head). v1 is warm-started from
    the previous step (a transient estimate; deterministic first init).
    o, d: (..., m, n)."""
    df = d.float()
    v = state.get('sa_v')
    if v is None or v.shape != df.shape[:-2] + (df.shape[-1],):
        v = torch.ones(df.shape[:-2] + (df.shape[-1],), device=d.device)
    for _ in range(iters):
        v = (df.mT @ (df @ v.unsqueeze(-1))).squeeze(-1)
        v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    u = (df @ v.unsqueeze(-1)).squeeze(-1)
    u = u / (u.norm(dim=-1, keepdim=True) + 1e-12)
    state['sa_v'] = v
    head = u.unsqueeze(-1) * v.unsqueeze(-2)                  # u1 v1^T
    return (gamma_t * o.float() - (gamma_t - 1.0) * head).to(o.dtype)


def _nearest_rotation(M):
    """Polar factor of (..., 3, 3) maps with determinant forced to +1
    (the closest proper rotation in Frobenius norm). SVD runs on CPU."""
    U, _, Vh = torch.linalg.svd(M.detach().float().cpu())
    sgn = torch.sign(torch.linalg.det(U @ Vh))
    U = torch.cat([U[..., :2], U[..., 2:] * sgn[..., None, None]], -1)
    return (U @ Vh).to(device=M.device, dtype=M.dtype)


def _so3_exp(w):
    """Rotation matrices exp(hat(w)) for axis-angle vectors w (..., 3),
    Rodrigues' formula with series for small angles. hat(w) v = w x v."""
    th2 = (w * w).sum(-1)
    th = th2.sqrt()
    small = th < 1e-3
    ths = torch.where(small, torch.ones_like(th), th)
    a = torch.where(small, 1 - th2 / 6, torch.sin(ths) / ths)
    b = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(ths)) / (ths * ths))
    z = torch.zeros_like(th)
    K = torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                     torch.stack([w[..., 2], z, -w[..., 0]], -1),
                     torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)
    eye = torch.eye(3, device=w.device, dtype=w.dtype)
    return eye + a[..., None, None] * K + b[..., None, None] * (K @ K)


class Muon(torch.optim.Optimizer):
    """Muon for `use_muon` groups, AdamW for the rest.

    Muon update (per parameter, matrices batched over leading dims):
        buf <- momentum * buf + grad
        d   <- grad + momentum * buf   (nesterov) else buf
        p   <- p - lr * NS5(d) * max(1, m/n)**0.5
    """

    def __init__(self, param_groups, lr=1e-3, momentum=0.95, nesterov=True,
                 ns_steps=5, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, betas=betas, eps=eps,
                        use_muon=False, weight_decay=weight_decay)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group['use_muon']:
                self._muon_step(group)
            elif group.get('rotor'):
                self._rotor_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _rotor_step(self, group):
        """Rotor update for per-block 3x3 maps (..., 3, 3) that are meant
        to be rotations (the model's rot_free tensor).

        Each map R is kept on SO(3) exactly. The Euclidean gradient G is
        read in the map's own frame, A = R^T G; only its turning part is
        used -- the three numbers w with dL/d(eps) of R exp(hat(eps)),
        w = (A21 - A12, A02 - A20, A10 - A01). Those go through Adam
        (group betas / eps, bias-corrected) and the step is applied as an
        actual rotation, R <- R exp(-lr * hat(step)) (Rodrigues), so a
        block with no consistent signal does not drift off the manifold
        and no block can stretch, collapse or reflect. On the first step
        the stored map is replaced by its nearest rotation (polar factor,
        determinant +1). No weight decay (it would shrink a rotation)."""
        lr = group['lr']
        b1, b2 = group['betas']
        eps = group['eps']
        for p in group['params']:
            g = p.grad
            if g is None:
                continue
            assert p.shape[-2:] == (3, 3), p.shape
            state = self.state[p]
            if 'step' not in state:
                state['step'] = 0
                state['exp_avg'] = p.new_zeros(p.shape[:-2] + (3,))
                state['exp_avg_sq'] = p.new_zeros(p.shape[:-2] + (3,))
            if state['step'] % 100 == 0:
                # (re)project onto SO(3): the initial projection, then a
                # guard against float drift from repeated products
                p.copy_(_nearest_rotation(p))
            state['step'] += 1
            t = state['step']
            A = p.mT.float() @ g.float()
            w = torch.stack([A[..., 2, 1] - A[..., 1, 2],
                             A[..., 0, 2] - A[..., 2, 0],
                             A[..., 1, 0] - A[..., 0, 1]], -1)
            m, v = state['exp_avg'], state['exp_avg_sq']
            m.mul_(b1).add_(w, alpha=1 - b1)
            v.mul_(b2).addcmul_(w, w, value=1 - b2)
            d = (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps)
            p.copy_((p.float() @ _so3_exp(-lr * d)).to(p.dtype))

    def _muon_step(self, group):
        lr = group['lr']
        momentum = group['momentum']
        names = group.get('names') or [''] * len(group['params'])
        # SAMuon-lite tail boost for this step (1.0 = plain Muon). The
        # step counter lives in the param group, so it is saved with the
        # optimizer state_dict and resumes exactly.
        gamma = group.get('sa_gamma', 1.0)
        if gamma != 1.0:
            t = group.get('sa_step', 0)
            group['_sa_gamma_t'] = 1.0 + (gamma - 1.0) * samuon_warmup_weight(
                t, group.get('sa_warmup', 0))
            group['sa_step'] = t + 1
        else:
            group['_sa_gamma_t'] = 1.0
        for name, p in zip(names, group['params']):
            g = p.grad
            if g is None:
                continue
            self._muon_update_one(group, name, p, g, lr, momentum)

    def _muon_update_one(self, group, name, p, g, lr, momentum):
        state = self.state[p]
        if 'momentum_buffer' not in state:
            state['momentum_buffer'] = torch.zeros_like(g)
        buf = state['momentum_buffer']
        buf.mul_(momentum).add_(g)
        d = g.add(buf, alpha=momentum) if group['nesterov'] else buf
        o = zeropower_via_newtonschulz5(d, steps=group['ns_steps'])
        gamma_t = group.get('_sa_gamma_t', 1.0)
        if gamma_t != 1.0:
            o = samuon_lite_reshape(o, d, gamma_t, state)
        # shape adjustment (modded-nanogpt): a [m, n] update's RMS
        # matches Adam-scale when scaled by max(1, m/n)**0.5.
        scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
        p.add_(o, alpha=-lr * scale)
        # decoupled weight decay (stage 0b: Moonshot's scaling recipe;
        # default 0.0 keeps the update byte-identical to the incumbent).
        wd = group.get('weight_decay', 0.0)
        if wd:
            p.mul_(1 - lr * wd)

    def _adamw_step(self, group):
        lr = group['lr']
        b1, b2 = group['betas']
        eps = group['eps']
        for p in group['params']:
            g = p.grad
            if g is None:
                continue
            state = self.state[p]
            if 'exp_avg' not in state:
                state['exp_avg'] = torch.zeros_like(g)
                state['exp_avg_sq'] = torch.zeros_like(g)
                state['step'] = 0
            m, v = state['exp_avg'], state['exp_avg_sq']
            state['step'] += 1
            t = state['step']
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            mh = m / (1 - b1 ** t)
            vh = v / (1 - b2 ** t)
            p.addcdiv_(mh, vh.sqrt().add_(eps), value=-lr)
        # weight_decay=0 by design: keeps the math equal to the incumbent
        # recipe's Adam-equivalent AdamW(weight_decay=0.0).


EXCLUDE_SUBSTR = ('emb', 'gate', 'quat', 'theta', 'beta', 'hmem_conv', 'stream_conv', 'ffn_conv', 'stem_conv', 'ctx_trace')


def split_muon_params(model, include=()):
    """Partition model.named_parameters() into (muon, adamw) lists of
    (name, param) pairs.

    Muon: matrix-shaped (ndim >= 2) parameters that either match the
    INCLUDE list (checked first -- the stage-0a fix routes the compose
    node's fusion matrices in by explicit name, single-variable, with
    every other name's routing unchanged) or contain none of
    EXCLUDE_SUBSTR (rot_free's per-block 3x3 maps, cross_mlp weights,
    the untied head). AdamW: embeddings, gates, quaternions, gains,
    biases, and every 1-dim parameter."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if p.ndim >= 2 and (any(s in name for s in include)
                            or not any(s in name for s in EXCLUDE_SUBSTR)):
            muon.append((name, p))
        else:
            adamw.append((name, p))
    return muon, adamw


class LOMuon(Muon):
    """Level-orthogonalized Muon for SCALE-TIED parameters
    (docs/OPERA_Optimizer_prereg.md stage 1).

    Muon orthogonalizes the SUMMED gradient of the compose node's fusion
    matrix -- a sum over log2(T) tree levels whose applications differ
    in count and input distribution. Newton-Schulz is approximately
    scale-invariant, so it already discards the 15:1 magnitude
    imbalance; what it cannot discard is which level's geometry
    dominates the sum's directions. LOMuon changes one thing:

        NS( sum_l G_l )   ->   NS( sum_l  w_l * NS(m_l) )

    -- the sum happens in WHITENED space, so every level contributes a
    direction vote rather than a magnitude vote, and one final NS
    restores Muon's unit-RMS update discipline.

    Per-level gradients arrive through the model's level-capture
    registry (opera_lm.model._LevelCapture router); this optimizer
    reads them instead of the summed .grad for the parameters named in
    lo_names. Uniform w_l = 1 (theory-free ablation) or derived
    w_l ~ 1/x_l (per-application-context steepest descent: Bernstein's
    RMS-operator-norm bound says a level consuming larger inputs should
    get a smaller dW budget; x_l is the registry's per-level input-RMS
    EMA).

    Zero new parameters; forward untouched; params not in lo_names get
    exactly Muon's update.
    """

    def __init__(self, param_groups, lo_names=(), lo_mode='uniform', **kw):
        super().__init__(param_groups, **kw)
        assert lo_mode in ('uniform', 'derived')
        self.lo_names = set(lo_names)
        self.lo_mode = lo_mode

    def _muon_update_one(self, group, name, p, g, lr, momentum):
        if name not in self.lo_names:
            super()._muon_update_one(group, name, p, g, lr, momentum)
            return
        from .model import level_capture_dict
        cap = level_capture_dict()
        if cap is None:
            super()._muon_update_one(group, name, p, g, lr, momentum)
            return
        grads, rms = cap['grads'], cap['rms']
        state = self.state[p]
        moms = state.setdefault('lo_mom', {})
        # uniform cadence: EVERY level's momentum decays each step;
        # levels present this step (curriculum / short sequences) get
        # the new gradient added on top.
        for m in moms.values():
            m.mul_(momentum)
        for (n, l), gl in grads.items():
            if n != name:
                continue
            if l in moms:
                moms[l].add_(gl)
            else:
                moms[l] = gl.detach().clone()
        if not moms:
            return
        if self.lo_mode == 'derived':
            base = max([r for r in rms.values() if r] or [1.0])
            w = {l: (base / rms[l]) if rms.get(l) else 1.0
                 for l in moms}
        else:
            w = {l: 1.0 for l in moms}
        u = None
        for l, m in moms.items():
            ul = zeropower_via_newtonschulz5(m, steps=group['ns_steps'])
            ul = ul * w[l]
            u = ul if u is None else u + ul
        u = zeropower_via_newtonschulz5(u, steps=group['ns_steps'])
        scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
        p.add_(u, alpha=-lr * scale)
        wd = group.get('weight_decay', 0.0)
        if wd:
            p.mul_(1 - lr * wd)

    def zero_grad(self, set_to_none=True):
        """Standard zero_grad, plus: the level-capture registry's
        gradient buffers are per-BACKWARD (they must not accumulate
        across steps). The per-level input-RMS EMA PERSISTS -- it is a
        running statistic, not a gradient."""
        super().zero_grad(set_to_none=set_to_none)
        from .model import level_capture_dict
        cap = level_capture_dict()
        if cap is not None:
            cap['grads'] = {}


class SOAP(Muon):
    """SOAP (Vyas et al. 2024, arXiv 2409.11321: Shampoo in Adam's
    eigenbasis) for the matrix-shaped (`use_muon`) groups, AdamW for the
    rest -- the same routing, schedule and resume machinery as Muon, with
    only the matrix update replaced. A different family from Muon: no
    orthogonalization; Adam (with its second-moment variance adaptation)
    is run in the slowly-changing eigenbasis of the Kronecker-factored
    gradient covariance.

    Per parameter G with dims (d_1, ..., d_k), following the reference
    implementation (github.com/nikhilvyas/SOAP):
        GG_i <- b2 * GG_i + (1 - b2) * G_(i) G_(i)^T        one per dim
        Q_i   = eigenvectors of GG_i (eigh once, then one QR power
                iteration every `precond_freq` steps)
        G'    = G x_1 Q_1^T ... x_k Q_k^T                     rotate
        m <- b1 m + (1 - b1) G' ;  v <- b2 v + (1 - b2) G'^2  Adam there
        W <- W - lr * (m / (sqrt(v) + eps)) rotated back, bias-corrected
    The first step only initializes the preconditioner (no update). Dims
    of size 1 or above `max_precond_dim` are left unrotated (plain Adam
    along them). The decompositions run on the CPU (MPS has no eigh/QR)."""

    def __init__(self, param_groups, soap_betas=(0.95, 0.95),
                 precond_freq=10, max_precond_dim=10000, soap_eps=1e-8, **kw):
        super().__init__(param_groups, **kw)
        self.soap_betas = soap_betas
        self.precond_freq = int(precond_freq)
        self.max_precond_dim = int(max_precond_dim)
        self.soap_eps = soap_eps

    @staticmethod
    def _project(g, Q, back=False):
        for q in Q:
            if q is None:
                g = g.permute(*range(1, g.ndim), 0)
            else:
                g = torch.tensordot(g, q, dims=[[0], [1 if back else 0]])
        return g

    @staticmethod
    def _decomp(fn, m):
        dev = m.device
        out = fn(m.detach().float().cpu())
        return out.to(dev)

    def _update_gg(self, state, g, b2):
        for i, gg in enumerate(state['GG']):
            if gg is None:
                continue
            other = [j for j in range(g.ndim) if j != i]
            outer = torch.tensordot(g, g, dims=[other, other])
            gg.lerp_(outer, 1 - b2)

    def _muon_update_one(self, group, name, p, g, lr, momentum):
        b1, b2 = self.soap_betas
        state = self.state[p]
        g = g.float()
        if 'step' not in state:
            state['step'] = 0
            state['exp_avg'] = torch.zeros_like(g)
            state['exp_avg_sq'] = torch.zeros_like(g)
            state['GG'] = [None if (d == 1 or d > self.max_precond_dim)
                           else torch.zeros(d, d, device=g.device)
                           for d in g.shape]
            self._update_gg(state, g, b2)
            # eigenvectors, largest eigenvalue first
            state['Q'] = [None if gg is None else self._decomp(
                lambda m: torch.linalg.eigh(
                    m + 1e-30 * torch.eye(m.shape[0]))[1].flip(1), gg)
                for gg in state['GG']]
            return                      # first step: initialization only
        Q = state['Q']
        gp = self._project(g, Q)
        m, v = state['exp_avg'], state['exp_avg_sq']
        state['step'] += 1
        t = state['step']
        m.mul_(b1).add_(gp, alpha=1 - b1)
        v.mul_(b2).addcmul_(gp, gp, value=1 - b2)
        step = lr * (1 - b2 ** t) ** 0.5 / (1 - b1 ** t)
        upd = self._project(m / v.sqrt().add_(self.soap_eps), Q, back=True)
        p.add_(upd.to(p.dtype), alpha=-step)
        wd = group.get('weight_decay', 0.0)
        if wd:
            p.mul_(1 - lr * wd)
        # preconditioner update AFTER the step (the current gradient must
        # not shape its own projection)
        self._update_gg(state, g, b2)
        if t % self.precond_freq == 0:
            m_orig = self._project(m, Q, back=True)
            newQ = []
            for i, (gg, q) in enumerate(zip(state['GG'], Q)):
                if gg is None:
                    newQ.append(None)
                    continue
                est = torch.einsum('ij,ik,kj->j', q, gg, q)   # diag(Q^T GG Q)
                idx = torch.argsort(est, descending=True)
                state['exp_avg_sq'] = state['exp_avg_sq'].index_select(i, idx)
                newQ.append(self._decomp(
                    lambda a: torch.linalg.qr(a)[0], gg @ q[:, idx]))
            state['Q'] = newQ
            state['exp_avg'] = self._project(m_orig, newQ)
