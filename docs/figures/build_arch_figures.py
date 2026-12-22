"""Architecture diagrams for the OPERA paper (docs/figures/arch_*.{svg,png}).

  python docs/figures/build_arch_figures.py

Drawn to match the canonical active v11 implementation in opera_lm/model.py
(opera_v11_arch_kwargs: block_mode='sheaf_seq', node_product='none',
trim_fusion_gate=True, norm_mode='layer', fold_impl='downsweep',
hmem_rule='gdelta', hmem_delta_p=32, peri_ln=True, dense_stream='convex',
hmem_v0_lerp=True, byte_stem_dim=round(112*d/320/16)*16, ffn_type='swiglu',
ffn_dim=d) and opera_lm/incremental.py:

  arch_overview   one sheaf_seq layer (serial tree -> delta memory -> SwiGLU)
  arch_node       4D block-gated compose node (rot_free, node_product='none')
  arch_fenwick    prefix states from Fenwick blocks (downsweep work count)
  arch_memory     rank-32 selective-erase Gated DeltaNet + V0-lerp, one step
  arch_decode     incremental decoding: what appending one byte touches
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'mathtext.fontset': 'dejavusans', 'svg.fonttype': 'none'})

INK = '#1f2430'
MUTED = '#6b7280'
TREE = ('#dbe8fb', '#2f6fd6')      # (fill, edge)
MEM = ('#fde4d0', '#d9622b')
MIX = ('#e3f2e6', '#2e8b57')
HEAD = ('#ece4f7', '#7a4fc2')
NEUTRAL = ('#f3f4f6', '#9ca3af')
HILITE = ('#ffe9a8', '#c98a00')
NEW = ('#d4f5dc', '#1f9d55')


def canvas(w, h, scale=0.80):
    fig, ax = plt.subplots(figsize=(w * scale, h * scale))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, text, colors=NEUTRAL, fs=9.5, weight='normal',
        ls='-', lw=1.3, color=INK, align='center'):
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.02,rounding_size=0.14',
                                fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        tx = x + w / 2 if align == 'center' else x + 0.16
        ax.text(tx, y + h / 2, text, ha=align, va='center', fontsize=fs,
                weight=weight, color=color, linespacing=1.32)


def arrow(ax, p, q, color=INK, lw=1.3, rad=0.0, ls='-', head=True):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>' if head else '-',
                                 mutation_scale=11, color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}',
                                 shrinkA=0, shrinkB=0))


def line(ax, pts, color=INK, lw=1.3, ls='-'):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle='round')


def op(ax, x, y, sym, colors=NEUTRAL, r=0.25, fs=12):
    fc, ec = colors
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=1.3))
    ax.text(x, y, sym, ha='center', va='center', fontsize=fs, color=INK)


def save(fig, name):
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=220,
                    bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print('wrote', name)


# --------------------------------------------------------------------------
def fig_overview():
    W, H = 12.8, 16.8
    fig, ax = canvas(W, H, scale=0.76)
    cx = W / 2 + 0.25
    ax.text(W / 2, H - 0.36, 'OPERA: one layer (serial sheaf_seq)', ha='center',
            fontsize=14, weight='bold', color=INK)
    ax.text(W / 2, H - 0.82,
            'no attention  ·  no tokenizer  ·  no positional encoding  ·  3 residual sublayers/layer',
            ha='center', fontsize=9.6, color=MUTED)

    # Input UTF-8 bytes
    chars = ['T', 'h', 'e', '␣', 'c', 'a', 't']
    x0 = cx - len(chars) * 0.62 / 2
    for i, c in enumerate(chars):
        box(ax, x0 + i * 0.62, 0.25, 0.50, 0.48, c, NEUTRAL, fs=10.5)
    ax.text(x0 - 0.22, 0.49, 'raw UTF-8 bytes', ha='right', va='center',
            fontsize=9, color=MUTED)

    # Embedding + Multi-Scale Causal Gated Byte-Ngram Stem
    box(ax, cx - 2.6, 1.05, 5.2, 0.56,
        'byte embedding (259 ids, $d = 4\\,n_b$)', NEUTRAL, fs=9.4)
    arrow(ax, (cx, 0.75), (cx, 1.03))

    box(ax, cx - 4.15, 1.92, 8.3, 0.82,
        'multi-scale causal gated byte-ngram stem  (disabled for BPE)\n'
        '$e + \\mathrm{RMSNorm}_{\\mathrm{peri}}(W_{\\mathrm{out}}(\\mathrm{SiLU}(\\mathrm{DWConv}_3(u_s)) \\odot \\mathrm{DWConv}_5(v_s)))$',
        NEUTRAL, fs=8.8)
    arrow(ax, (cx, 1.63), (cx, 1.90))

    # Layer box
    ly0, ly1 = 3.15, 13.72
    box(ax, 0.35, ly0, W - 0.70, ly1 - ly0, '',
        ('#ffffff', '#9ca3af'), ls='--', lw=1.15)
    ax.text(0.55, ly1 - 0.16,
            'layer $\\ell$  ($\\times L$)\n'
            '$\\mathrm{RMSNorm}_{\\mathrm{peri}}$ $1/\\sqrt{3L}$, FFN $W_{\\mathrm{out}}$ $1/\\sqrt{2L}$',
            fontsize=8.2, weight='bold', color=MUTED, va='top', linespacing=1.30)

    # DenseStream + 4-tap stream DWConv
    arrow(ax, (cx, 2.76), (cx, 3.55))
    box(ax, cx - 3.9, 3.57, 7.8, 0.62,
        'convex DenseStream ($\\ell \\geq 1$)  $\\to$  4-tap causal stream DWConv',
        NEUTRAL, fs=9.1)

    # Residual backbone coordinates (clean left gutter with zero overlap)
    rx = 1.05

    # ---------------- Sublayer 1: 4D Block-Gated Fenwick Tree + Transport Diff
    arrow(ax, (cx, 4.21), (cx, 4.65))
    line(ax, [(cx, 4.44), (rx, 4.44), (rx, 7.05)], color=TREE[1], lw=1.35)
    arrow(ax, (rx, 7.05), (cx - 0.27, 7.05), color=TREE[1], lw=1.35)
    ax.text(rx + 0.14, 5.75, 'residual\nstream $h$', fontsize=8.0,
            color=TREE[1], va='center')

    box(ax, cx - 3.5, 4.67, 7.0, 0.44,
        'Pre-LN:  $x = \\mathrm{LayerNorm}(h)$', TREE, fs=9.0)
    arrow(ax, (cx, 5.13), (cx, 5.38))
    box(ax, cx - 4.30, 5.40, 8.60, 0.64,
        'bottom-up dyadic tree + top-down downsweep Fenwick fold\n'
        '$p_t$ from $\\leq \\lfloor\\log_2 t\\rfloor+1$ blocks  ($\\mathcal{O}(T)$ composes/layer; $2T - \\log_2 T - 2$ for $T=2^K$)',
        TREE, fs=8.35)
    arrow(ax, (cx, 6.06), (cx, 6.29))
    box(ax, cx - 3.95, 6.31, 7.9, 0.48,
        'sheaf-inspired diff:  $\\mathrm{RMSNorm}_{\\mathrm{peri}}(W_{\\mathrm{mix}}\\,p_t + W_{\\mathrm{cob}}(x_t - p_{t-1}))$',
        TREE, fs=8.7)
    op(ax, cx, 7.05, '+', TREE, r=0.23, fs=12)
    arrow(ax, (cx, 6.81), (cx, 6.82))
    ax.text(cx + 0.38, 7.05, '$x_{\\mathrm{frame},t}$', fontsize=9.2,
            va='center', color=INK)

    # ---------------- Sublayer 2: Rank-32 Selective-Erase Gated DeltaNet
    arrow(ax, (cx, 7.30), (cx, 7.75))
    line(ax, [(cx, 7.53), (rx, 7.53), (rx, 10.30)], color=MEM[1], lw=1.35)
    arrow(ax, (rx, 10.30), (cx - 0.27, 10.30), color=MEM[1], lw=1.35)
    ax.text(rx + 0.14, 8.95, 'skip\n$x_{\\mathrm{frame}}$', fontsize=8.0,
            color=MEM[1], va='center')

    box(ax, cx - 3.95, 7.77, 7.9, 0.44,
        'Pre-norm:  $u_{\\mathrm{mem},t} = \\mathrm{RMSNorm}(x_{\\mathrm{frame},t})$',
        MEM, fs=9.0)
    arrow(ax, (cx, 8.23), (cx, 8.47))
    box(ax, cx - 4.10, 8.49, 8.2, 0.80,
        'rank-32 selective-erase Gated DeltaNet ($H$ heads, $P=32$, 4-tap DWConv)\n'
        '$S_t = a_t S_{t-1}(I_{32} - \\beta_t k_{t-1}k_{t-1}^\\top) + \\beta_t v_t k_{t-1}^\\top$,  $r_t = S_t k_t$  (+ V0-lerp for $\\ell \\geq 1$)',
        MEM, fs=8.45)
    arrow(ax, (cx, 9.31), (cx, 9.54))
    box(ax, cx - 3.95, 9.56, 7.9, 0.46,
        '$\\mathrm{RMSNorm}_{\\mathrm{peri}}(\\gamma_\\ell \\odot W_o\\,\\mathrm{LayerNorm}_{32H}(r_t))$',
        MEM, fs=8.9)
    op(ax, cx, 10.30, '+', MEM, r=0.23, fs=12)
    arrow(ax, (cx, 10.04), (cx, 10.07))
    ax.text(cx + 0.38, 10.30, '$h_{\\mathrm{mid},t}$', fontsize=9.2,
            va='center', color=INK)

    # ---------------- Sublayer 3: SwiGLU FFN
    arrow(ax, (cx, 10.55), (cx, 11.00))
    line(ax, [(cx, 10.78), (rx, 10.78), (rx, 12.82)], color=MIX[1], lw=1.35)
    arrow(ax, (rx, 12.82), (cx - 0.27, 12.82), color=MIX[1], lw=1.35)
    ax.text(rx + 0.14, 11.82, 'skip\n$h_{\\mathrm{mid}}$', fontsize=8.0,
            color=MIX[1], va='center')

    box(ax, cx - 3.5, 11.02, 7.0, 0.44,
        'Pre-LN:  $u_{\\mathrm{ffn},t} = \\mathrm{LayerNorm}(h_{\\mathrm{mid},t})$',
        MIX, fs=9.0)
    arrow(ax, (cx, 11.48), (cx, 11.72))
    box(ax, cx - 4.15, 11.74, 8.30, 0.56,
        'SwiGLU FFN  ($d_{\\mathrm{ffn}} = d$, $W_{\\mathrm{out}}$ at $1/\\sqrt{2L}$)  $\\to$  $\\mathrm{RMSNorm}_{\\mathrm{peri}}$',
        MIX, fs=8.85)
    op(ax, cx, 12.82, '+', MIX, r=0.23, fs=12)
    arrow(ax, (cx, 12.32), (cx, 12.57))
    ax.text(cx + 0.38, 12.82, '$h_{\\mathrm{out},t}$', fontsize=9.2,
            va='center', color=INK)

    # Output head
    arrow(ax, (cx, 13.07), (cx, 14.12))
    ax.text(cx + 0.18, 13.86, 'next layer / head', fontsize=8.4, color=MUTED)
    box(ax, cx - 3.1, 14.14, 6.2, 0.68,
        'Stream LayerNorm($d$)  $\\to$  byte head (259)\n'
        '(+ training-only MTP-4 adapters, discarded at inference)',
        HEAD, fs=8.8)
    arrow(ax, (cx, 14.84), (cx, 15.20))
    ax.text(cx, 15.46, 'next-byte distribution (259 logits)', ha='center',
            fontsize=9.4, color=INK)

    save(fig, 'arch_overview')


# --------------------------------------------------------------------------
def fig_node():
    W, H = 11.4, 11.0
    fig, ax = canvas(W, H, scale=0.80)
    cx = W / 2
    ax.text(cx, H - 0.38, 'Active 4D block-gated compose node (rot_free, g₂ = 0)',
            ha='center', fontsize=13.4, weight='bold', color=INK)
    ax.text(cx, H - 0.80,
            'node_product = none  ·  trim_fusion_gate = True  ·  norm_mode = layer (full-vector LayerNorm)',
            ha='center', fontsize=9.1, color=MUTED)

    box(ax, 1.0, 0.55, 3.6, 0.78, 'left child  $h_L = (s_L, v_L)$\n($n_b$ blocks of $1+3$)', TREE, fs=9.5)
    box(ax, 6.8, 0.55, 3.6, 0.78, 'right child  $h_R = (s_R, v_R)$\n($n_b$ blocks of $1+3$)', TREE, fs=9.5)

    box(ax, 1.0, 2.05, 3.6, 0.78,
        "$v'_L = R_L\\,v_L$,   $s'_L = s_L$\n($R_L \\in \\mathbb{R}^{n_b\\times 3\\times 3}$)",
        NEUTRAL, fs=9.4)
    box(ax, 6.8, 2.05, 3.6, 0.78,
        "$v'_R = R_R\\,v_R$,   $s'_R = s_R$\n($R_R \\in \\mathbb{R}^{n_b\\times 3\\times 3}$)",
        NEUTRAL, fs=9.4)
    arrow(ax, (2.8, 1.35), (2.8, 2.03))
    arrow(ax, (8.6, 1.35), (8.6, 2.03))

    # Content-dependent asymmetric gates (2 channels per block)
    box(ax, 7.45, 3.65, 3.45, 1.05,
        'fusion gates (2 per block)\n$(g_0, g_1) = \\sigma(W_g[h_L; h_R] + b_g)$\nno Hamilton product ($g_2 = 0$)',
        MIX, fs=8.8)
    line(ax, [(10.4, 0.94), (11.0, 0.94), (11.0, 4.18), (10.92, 4.18)],
         color=MIX[1], lw=1.15, ls='--')
    arrow(ax, (10.96, 4.18), (10.90, 4.18), color=MIX[1], lw=1.15, ls='--')
    line(ax, [(1.0, 0.94), (0.38, 0.94), (0.38, 0.22), (11.12, 0.22), (11.12, 4.02)],
         color=MIX[1], lw=1.15, ls='--')
    arrow(ax, (11.12, 4.02), (10.90, 4.02), color=MIX[1], lw=1.15, ls='--')

    # Gated linear fusion
    box(ax, 0.65, 3.65, 6.15, 1.05,
        'asymmetric gated fusion (per 4D block)\n'
        "$f_s = g_0 s'_L + g_1 s'_R$,   $f_{\\mathrm{vec}} = g_0 v'_L + g_1 v'_R$",
        MIX, fs=9.6)
    arrow(ax, (2.8, 2.85), (2.8, 3.63))
    arrow(ax, (8.6, 2.85), (5.5, 3.63))
    arrow(ax, (7.43, 4.18), (6.82, 4.18), color=MIX[1])

    box(ax, 2.1, 5.45, 7.2, 0.72,
        'output per-block map:  $f_v = R_O\\,f_{\\mathrm{vec}}$   ($R_O \\in \\mathbb{R}^{n_b\\times 3\\times 3}$)',
        NEUTRAL, fs=9.6)
    arrow(ax, (3.72, 4.72), (4.85, 5.43))

    box(ax, 2.1, 6.75, 7.2, 0.74,
        'LayerNorm($d$), then overflow-safe activation\n'
        '$\\phi(z) = \\tanh(z) + 0.1z$',
        NEUTRAL, fs=9.5)
    arrow(ax, (cx, 6.19), (cx, 6.73))

    box(ax, 3.3, 8.10, 4.8, 0.74,
        'parent  $h_{\\mathrm{parent}} = [f_s, f_v]_{\\mathrm{norm,\\phi}}$',
        TREE, fs=10.1, weight='bold')
    arrow(ax, (cx, 7.51), (cx, 8.08))

    ax.text(cx, 9.40,
            '$R_L, R_R, R_O$ initialized at $I_3 + \\mathcal{N}(0, 0.1^2)$ (unconstrained 3×3 maps, optimized by Muon)\n'
            'Hamilton product ($g_2$) and SO(3) parameterization were falsified and retired (Appendix B)',
            ha='center', fontsize=8.8, color=MUTED, linespacing=1.42)
    save(fig, 'arch_node')


# --------------------------------------------------------------------------
def tree_layout(T=8, dx=1.15, x0=1.55, y0=0.9, dy=1.35):
    """{(level, j): (x, y)} for a balanced binary tree over T leaves."""
    pos = {}
    for j in range(T):
        pos[(0, j)] = (x0 + j * dx, y0)
    k = 1
    while (1 << k) <= T:
        for j in range(T >> k):
            a, b = pos[(k - 1, 2 * j)], pos[(k - 1, 2 * j + 1)]
            pos[(k, j)] = ((a[0] + b[0]) / 2, y0 + k * dy)
        k += 1
    return pos


def span(k, j):
    a, b = j * (1 << k) + 1, (j + 1) * (1 << k)
    return f'{a}' if a == b else f'{a}–{b}'


def draw_tree(ax, pos, style):
    for (k, j), (x, y) in pos.items():
        if k > 0:
            for c in (2 * j, 2 * j + 1):
                cx, cy = pos[(k - 1, c)]
                line(ax, [(cx, cy + 0.28), (x, y - 0.28)], color='#c3c8d0', lw=1.1)
    for key, (x, y) in pos.items():
        colors, lw = style(key)
        w = 0.62 if key[0] == 0 else 0.95
        box(ax, x - w / 2, y - 0.27, w, 0.54, span(*key), colors, fs=9, lw=lw)


def fig_fenwick():
    W, H = 15.6, 7.6
    fig, ax = canvas(W, H)
    ax.text(W / 2, H - 0.35, 'Prefix states from Fenwick blocks: position is structure',
            ha='center', fontsize=14, weight='bold', color=INK)
    pos = tree_layout()
    pick = {(2, 0), (1, 2), (0, 6)}                 # prefix 7 = 4 + 2 + 1
    draw_tree(ax, pos, lambda key: (HILITE, 2.0) if key in pick else (TREE, 1.1))
    for i in range(8):
        ax.text(pos[(0, i)][0], 0.3, f'byte {i + 1}', ha='center', fontsize=8.5,
                color=MUTED)
    for k in range(4):
        ax.text(0.05, pos[(0, 0)][1] + k * 1.35, f'level {k}', fontsize=8.5,
                color=MUTED, va='center')
    ax.text(5.0, 6.35,
            'prefix of length 7 = 111₂  →  blocks [1–4], [5–6], [7]\n'
            'prefix state $p_7 = ([1\\text{–}4] \\circ [5\\text{–}6]) \\circ [7]$'
            '   (∘ = the same compose node)',
            ha='center', fontsize=10, color=INK, linespacing=1.5)

    tx = 10.5
    ax.text(tx, 5.75, 'n', fontsize=10, weight='bold', color=INK)
    ax.text(tx + 0.72, 5.75, 'binary', fontsize=10, weight='bold', color=INK)
    ax.text(tx + 2.10, 5.75, 'blocks folded', fontsize=10, weight='bold', color=INK)
    rows = [(5, '101', '[1–4] ∘ [5]'), (6, '110', '[1–4] ∘ [5–6]'),
            (7, '111', '[1–4] ∘ [5–6] ∘ [7]'), (8, '1000', '[1–8]  (one node)')]
    for i, (n, b, blk) in enumerate(rows):
        y = 5.1 - i * 0.62
        if n == 7:
            box(ax, tx - 0.15, y - 0.27, 4.85, 0.54, '', HILITE, lw=1.0)
        ax.text(tx, y, str(n), fontsize=10, color=INK, va='center')
        ax.text(tx + 0.72, y, b, fontsize=10, color=INK, va='center',
                family='DejaVu Sans Mono')
        ax.text(tx + 2.10, y, blk, fontsize=10, color=INK, va='center')
    ax.text(tx - 0.15, 1.65,
            'Per prefix: ≤ ⌊log₂ n⌋ + 1 blocks.\n'
            'Shared downsweep (active training path):\n'
            'for $T = 2^K$: $2T - \\log_2 T - 2 = \\mathcal{O}(T)$ composes/layer\n'
            'in $\\mathcal{O}(\\log T)$ depth (2,036 at T=1024).\n'
            'Unshared compacted fold: 4,097 at T=1024.',
            fontsize=8.65, color=MUTED, linespacing=1.42)
    save(fig, 'arch_fenwick')


# --------------------------------------------------------------------------
def fig_memory():
    W, H = 15.0, 8.6
    fig, ax = canvas(W, H, scale=0.78)
    ax.text(W / 2, H - 0.36,
            'Rank-32 selective-erase Gated DeltaNet + V0-lerp (one step, per layer)',
            ha='center', fontsize=13.5, weight='bold', color=INK)
    ax.text(W / 2, H - 0.78,
            'H heads (round(37 d / 320)), head dim P = 32  ·  tied query qₜ = kₜ  ·  lagged write key kₜ₋₁',
            ha='center', fontsize=9.1, color=MUTED)

    # Frame-conditioned input
    box(ax, 0.45, 0.62, 4.2, 0.78,
        'frame-conditioned stream\n$u_{\\mathrm{mem},t} = \\mathrm{RMSNorm}(x_{\\mathrm{frame},t})$',
        TREE, fs=9.0)
    box(ax, 5.15, 0.62, 3.3, 0.78,
        '4-tap causal DWConv\n(on projected $k, v$ channels)',
        NEUTRAL, fs=8.8)
    arrow(ax, (4.67, 1.01), (5.13, 1.01))

    # Projections (clean vertical clearance above dotted tied-query line)
    box(ax, 0.45, 2.55, 2.85, 0.94,
        'L₂-normalized key\n$k_t = \\tilde{k}_t / \\|\\tilde{k}_t\\|_2 \\in \\mathbb{R}^{H\\times 32}$\n(lagged $k_{t-1}$ writes)',
        MEM, fs=8.4)
    box(ax, 3.65, 2.55, 3.25, 0.94,
        'value + Layer-0 V0-lerp\n$v_t \\leftarrow v_t + g_{v0} \\odot (v^{(0)}_t - v_t)$\n($\\ell \\geq 1$, low-rank gate)',
        MEM, fs=8.4)
    box(ax, 7.25, 2.55, 2.55, 0.94,
        'per-head gates\n$a_t = \\sigma(W_f u_t + b_f)$\n$\\beta_t = \\sigma(W_\\beta u_t + b_\\beta) \\in (0,1)$',
        MIX, fs=8.4)

    line(ax, [(6.80, 1.42), (6.80, 1.98), (1.87, 1.98), (1.87, 2.53)])
    arrow(ax, (1.87, 2.25), (1.87, 2.53))
    arrow(ax, (5.27, 1.98), (5.27, 2.53))
    line(ax, [(2.55, 1.42), (2.55, 1.66), (8.52, 1.66), (8.52, 2.53)], color=MIX[1])
    arrow(ax, (8.52, 2.25), (8.52, 2.53), color=MIX[1])

    # Delta-rule matrix state update box (extra horizontal padding)
    box(ax, 0.65, 4.45, 6.45, 1.56,
        'rank-1 delta-rule selective erasure + write\n'
        '$S_t = a_t\\,S_{t-1}\\,(I_{32} - \\beta_t\\,k_{t-1} k_{t-1}^\\top) + \\beta_t\\,v_t k_{t-1}^\\top$\n'
        '(generalized Householder factor; fixed state $H \\times 32 \\times 32$)',
        MEM, fs=8.85)
    arrow(ax, (1.87, 3.51), (2.25, 4.43))
    arrow(ax, (5.27, 3.51), (4.40, 4.43))
    arrow(ax, (8.52, 3.51), (6.30, 4.43), color=MIX[1], rad=-0.10)

    # Recurrent state loop
    box(ax, 7.72, 4.74, 2.38, 0.98,
        'matrix state $S_t$\n$H \\times 32 \\times 32$\n(constant in $T$)',
        MEM, fs=9.0, weight='bold')
    arrow(ax, (7.12, 5.23), (7.70, 5.23))
    arrow(ax, (8.91, 5.74), (3.88, 6.03), rad=0.32, color=MEM[1], ls='--')
    ax.text(6.65, 6.72, 'carried to $t+1$  (previous state $S_{t-1}$, no KV cache growth)',
            fontsize=8.5, color=MEM[1], ha='center')

    # Query readout
    op(ax, 11.25, 5.23, '×', MEM, r=0.30, fs=13)
    ax.text(11.25, 5.72, 'read\n$r_t = S_t k_t$', ha='center', fontsize=8.4, color=INK)
    arrow(ax, (10.12, 5.23), (10.93, 5.23))
    # Tied query line cleanly below middle boxes (y=2.22, well below y=2.55)
    line(ax, [(1.87, 2.22), (11.25, 2.22), (11.25, 4.91)], color=MEM[1], ls=':', lw=1.35)
    arrow(ax, (11.25, 4.60), (11.25, 4.91), color=MEM[1], ls=':', lw=1.35)
    ax.text(11.08, 2.02, 'tied query $q_t = k_t$', fontsize=8.2, color=MEM[1], ha='right')

    # Output norm + projection + PeriMixNorm
    box(ax, 12.00, 4.52, 2.65, 1.42,
        'LayerNorm($32H$)\n$\\to W_o \\to \\odot \\gamma_\\ell$\n$\\to \\mathrm{RMSNorm}_{\\mathrm{peri}}$\n(scale $1/\\sqrt{3L}$)',
        NEUTRAL, fs=8.6)
    arrow(ax, (11.57, 5.23), (11.98, 5.23))
    arrow(ax, (13.32, 4.50), (13.32, 3.55))
    ax.text(13.32, 3.42, 'residual + to\n$x_{\\mathrm{frame},t}$', ha='center', va='top',
            fontsize=8.8, color=INK, linespacing=1.32)

    ax.text(W / 2, 0.08,
            'Trained via fused warp-resident Triton kernel (v2: CKPT=16; Flash-OPERA v3.1: chunk-32 WY parallel scan) '
            'and Metal SIMD shader',
            ha='center', fontsize=8.7, color=MUTED)
    save(fig, 'arch_memory')


# --------------------------------------------------------------------------
def fig_decode():
    W, H = 15.4, 7.2
    fig, ax = canvas(W, H)
    ax.text(W / 2, H - 0.35, 'Incremental decoding: what appending byte 8 touches',
            ha='center', fontsize=14, weight='bold', color=INK)
    pos = tree_layout()
    new = {(0, 7), (1, 3), (2, 1), (3, 0)}
    draw_tree(ax, pos, lambda key: (NEW, 2.0) if key in new else (NEUTRAL, 1.0))
    for i in range(8):
        ax.text(pos[(0, i)][0], 0.3, f'byte {i + 1}', ha='center', fontsize=8.5,
                color=NEW[1] if i == 7 else MUTED)
    ax.text(10.6, 5.4, 'new nodes (green): the leaf plus\none ancestor per completed level\n'
            '→ ≤ log₂T + 1 composes per layer', fontsize=10, color=INK, linespacing=1.45)
    ax.text(10.6, 3.65, 'existing nodes never change\n(each covers a fixed span)',
            fontsize=10, color=INK, linespacing=1.45)
    ax.text(10.6, 1.75, 'rank-32 Gated DeltaNet state\n($H \\times 32 \\times 32$ per layer) and\n'
            'conv histories stay constant in T', fontsize=10, color=INK, linespacing=1.45)
    save(fig, 'arch_decode')


if __name__ == '__main__':
    fig_overview()
    fig_node()
    fig_fenwick()
    fig_memory()
    fig_decode()
