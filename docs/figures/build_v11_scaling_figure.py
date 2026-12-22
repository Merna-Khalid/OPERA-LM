"""Canonical scaling fits and Figure 5 generator for the OPERA preprint.

  python docs/figures/build_v11_scaling_figure.py

Builds both:
  docs/figures/v11_scaling_fits.json       unrounded run table, power-law fits,
                                           and every secondary derived ratio
                                           cited in Sections 5.1 and 5.4
  docs/figures/v11_scaling_5family.png     Figure 5 with corrected x-axis label
                                           ("Dense Compute Proxy C_proxy = 6 N D_units")

All exact integer parameter counts, step counts, pool mean sequence lengths,
and held-out BPB scores come directly from the completed Colab training logs
(`OPERA_v11_Scale_done.ipynb` and `OPERA_v11_Paper_Completion_done.ipynb`).
The power-law fits call `experiments.ladder.fit_power_law` directly.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from experiments import ladder  # noqa: E402

BATCH = 32
RATIO = 20

# Pool metadata extracted from the completed Colab runs
POOLS = {
    'fineweb_bytes_T1024_4GB': {
        'total_tokens': 4000000000,
        'n_seqs': 4316393,
        'mean_seq_len': 4000000000 / 4316393,
        'units_per_byte': 1.0,
        'vocab_size': 259,
        'unit': 'byte',
    },
    'fineweb_tok_T1024_4GB': {
        'n_seqs': 1391170,
        'mean_seq_len': 699.044037,
        'mean_seq_len_bounds': [699.042574, 699.045499],
        'units_per_byte': 0.24428755269798022,
        'bytes_per_token': 1.0 / 0.24428755269798022,
        'vocab_size': 16384,
        'unit': 'bpe_token',
    },
}

# Canonical FineWeb-Edu r=20 rungs (seed=42 for the single-seed curve fits;
# 3-seed replicates at ~15M are stored in `seeds_bpb` for full provenance).
RUNGS = [
    # OPERA-Byte (v11, L=3 width ladder)
    {'arm': 'fw_d320_L3_r20_v11', 'group': 'opera_v11', 'd': 320, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 5681187, 'steps': 3832,
     'bpb': 1.5214, 'simplewiki_bpb': 1.7896},
    {'arm': 'fw_d512_L3_r20_v11', 'group': 'opera_v11', 'd': 512, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 14287171, 'steps': 9636,
     'bpb': 1.3761, 'simplewiki_bpb': 1.6151},
    {'arm': 'fw_d768_L3_r20_v11', 'group': 'opera_v11', 'd': 768, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 32006243, 'steps': 21587,
     'bpb': 1.2703, 'simplewiki_bpb': 1.4871},
    {'arm': 'fw_d1024_L3_r20_v11', 'group': 'opera_v11', 'd': 1024, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 56423867, 'steps': 38055,
     'bpb': 1.2018, 'simplewiki_bpb': 1.4188},
    # OPERA-Byte depth check (384x6, 3 seeds)
    {'arm': 'fw_d384_L6_r20_v11', 'group': 'opera_v11_depth', 'd': 384, 'L': 6,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 15801289, 'steps': 10657,
     'bpb': 1.3456, 'simplewiki_bpb': 1.5756,
     'seeds_bpb': {'42': 1.3456, '43': 1.3465, '44': 1.3457},
     'seeds_simplewiki_bpb': {'42': 1.5756, '43': 1.5762, '44': 1.5691},
     'mean_3seed_bpb': (1.3456 + 1.3465 + 1.3457) / 3.0},
    # OPERA w/o Tree (gdnotree, L=3 + 384x6 depth check)
    {'arm': 'fw_d320_L3_r20_gdnotree', 'group': 'gdnotree', 'd': 320, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 5722728, 'steps': 3860,
     'bpb': 1.5212, 'simplewiki_bpb': 1.7838},
    {'arm': 'fw_d512_L3_r20_gdnotree', 'group': 'gdnotree', 'd': 512, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 14366072, 'steps': 9690,
     'bpb': 1.3810, 'simplewiki_bpb': 1.6195},
    {'arm': 'fw_d768_L3_r20_gdnotree', 'group': 'gdnotree', 'd': 768, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 32074144, 'steps': 21632,
     'bpb': 1.2766, 'simplewiki_bpb': 1.5010},
    {'arm': 'fw_d384_L6_r20_gdnotree', 'group': 'gdnotree_depth', 'd': 384, 'L': 6,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 15831307, 'steps': 10678,
     'bpb': 1.3428, 'simplewiki_bpb': 1.5633},
    # Transformer-Byte (RoPE + QK-Norm + Muon, L=3; 640x3 has 3 seeds)
    {'arm': 'tfb_d384_L3_r20_rope_qknorm', 'group': 'tf_byte', 'd': 384, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 5523715, 'steps': 3726,
     'bpb': 1.5840, 'simplewiki_bpb': None},
    {'arm': 'tfb_d640_L3_r20_rope_qknorm', 'group': 'tf_byte', 'd': 640, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 15104003, 'steps': 10187,
     'bpb': 1.4309, 'simplewiki_bpb': None,
     'seeds_bpb': {'42': 1.4309, '43': 1.4283, '44': 1.4301},
     'mean_3seed_bpb': (1.4309 + 1.4283 + 1.4301) / 3.0},
    {'arm': 'tfb_d960_L3_r20_rope_qknorm', 'group': 'tf_byte', 'd': 960, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 33714883, 'steps': 22739,
     'bpb': 1.3257, 'simplewiki_bpb': None},
    {'arm': 'tfb_d1280_L3_r20_rope_qknorm', 'group': 'tf_byte', 'd': 1280, 'L': 3,
     'pool': 'fineweb_bytes_T1024_4GB', 'params': 59698563, 'steps': 40263,
     'bpb': 1.2619, 'simplewiki_bpb': None},
    # Transformer-BPE (RoPE + QK-Norm + Muon, V=16384, L=3)
    {'arm': 'tft_d256_L3_r20_qknorm', 'group': 'tf_tok', 'd': 256, 'L': 3,
     'pool': 'fineweb_tok_T1024_4GB', 'params': 10775168, 'steps': 9634,
     'bpb': 1.3667, 'simplewiki_bpb': None},
    {'arm': 'tft_d384_L3_r20_qknorm', 'group': 'tf_tok', 'd': 384, 'L': 3,
     'pool': 'fineweb_tok_T1024_4GB', 'params': 17923840, 'steps': 16026,
     'bpb': 1.2762, 'simplewiki_bpb': None},
    {'arm': 'tft_d512_L3_r20_qknorm', 'group': 'tf_tok', 'd': 512, 'L': 3,
     'pool': 'fineweb_tok_T1024_4GB', 'params': 26252160, 'steps': 23472,
     'bpb': 1.2165, 'simplewiki_bpb': None},
    {'arm': 'tft_d768_L3_r20_qknorm', 'group': 'tf_tok', 'd': 768, 'L': 3,
     'pool': 'fineweb_tok_T1024_4GB', 'params': 46447744, 'steps': 41528,
     'bpb': 1.1428, 'simplewiki_bpb': None},
    {'arm': 'tft_d1024_L3_r20_qknorm', 'group': 'tf_tok', 'd': 1024, 'L': 3,
     'pool': 'fineweb_tok_T1024_4GB', 'params': 71361920, 'steps': 63804,
     'bpb': 1.0950, 'simplewiki_bpb': None},
    # OPERA-BPE control (v10tok, V=16384, 512x3)
    {'arm': 'fw_d512_L3_r20_v10tok', 'group': 'opera_v10tok', 'd': 512, 'L': 3,
     'pool': 'fineweb_tok_T1024_4GB', 'params': 31300488, 'steps': 27986,
     'bpb': 1.1839, 'simplewiki_bpb': None},
]


def invert_power_law(fit, target_bpb):
    E, A, al = fit['E'], fit['A'], fit['alpha']
    return ((target_bpb - E) / A) ** (-1.0 / al)


def eval_power_law(fit, C):
    return fit['E'] + fit['A'] * (C ** (-fit['alpha']))


def main():
    # Populate exact D_units, raw_text_bytes, and C_proxy
    rows = []
    groups = {}
    for item in RUNGS:
        r = dict(item)
        pm = POOLS[r['pool']]
        D_units = r['steps'] * BATCH * pm['mean_seq_len']
        C_proxy = 6.0 * r['params'] * D_units
        r['D_units'] = D_units
        r['raw_text_bytes'] = D_units / pm['units_per_byte']
        r['C_proxy'] = C_proxy
        rows.append(r)
        groups.setdefault(r['group'], []).append(r)

    # Fit power laws for the L=3 multi-rung families using ladder.fit_power_law
    fits = {}
    for g in ('opera_v11', 'gdnotree', 'tf_byte', 'tf_tok'):
        pts = sorted(groups[g], key=lambda x: x['C_proxy'])
        E, A, al, rmse = ladder.fit_power_law(
            [p['C_proxy'] for p in pts],
            [p['bpb'] for p in pts],
        )
        fits[g] = dict(E=E, A=A, alpha=al, rmse=rmse, n=len(pts))

    by_arm = {r['arm']: r for r in rows}
    op_l3 = sorted(groups['opera_v11'], key=lambda x: x['C_proxy'])
    tft_l3 = sorted(groups['tf_tok'], key=lambda x: x['C_proxy'])

    tf_1280 = by_arm['tfb_d1280_L3_r20_rope_qknorm']
    op_768 = by_arm['fw_d768_L3_r20_v11']
    op_1024 = by_arm['fw_d1024_L3_r20_v11']
    op_384x6 = by_arm['fw_d384_L6_r20_v11']
    op_bpe = by_arm['fw_d512_L3_r20_v10tok']

    # Direct log-linear interpolation between OPERA-Byte 768x3 and 1024x3
    t_op = (tf_1280['bpb'] - op_768['bpb']) / (op_1024['bpb'] - op_768['bpb'])
    C_op_loglin = math.exp(
        math.log(op_768['C_proxy'])
        + t_op * (math.log(op_1024['C_proxy']) - math.log(op_768['C_proxy']))
    )
    ratio_loglin = tf_1280['C_proxy'] / C_op_loglin

    # Full 4-point power-law inversion
    C_op_fit = invert_power_law(fits['opera_v11'], tf_1280['bpb'])
    ratio_full_fit = tf_1280['C_proxy'] / C_op_fit

    # Leave-one-rung-out sensitivity on OPERA-Byte L=3
    loo = []
    for skip_idx in range(len(op_l3)):
        sub = [p for i, p in enumerate(op_l3) if i != skip_idx]
        Es, As, als, rmses = ladder.fit_power_law(
            [p['C_proxy'] for p in sub],
            [p['bpb'] for p in sub],
        )
        C_s = ((tf_1280['bpb'] - Es) / As) ** (-1.0 / als)
        loo.append({
            'dropped_arm': op_l3[skip_idx]['arm'],
            'E': Es, 'A': As, 'alpha': als, 'rmse': rmses,
            'C_opera_at_target': C_s,
            'ratio': tf_1280['C_proxy'] / C_s,
        })

    # Uninterpolated rung comparison (768x3 vs 1280x3)
    uninterp_ratio = tf_1280['C_proxy'] / op_768['C_proxy']

    # Depth check (384x6 vs L=3 fit at matched C_proxy)
    l3_pred_at_384x6 = eval_power_law(fits['opera_v11'], op_384x6['C_proxy'])

    # OPERA-BPE vs Transformer-BPE fit and log-linear interpolation (512x3 to 768x3)
    tft_bpe_fit = eval_power_law(fits['tf_tok'], op_bpe['C_proxy'])
    tft_512 = by_arm['tft_d512_L3_r20_qknorm']
    tft_768 = by_arm['tft_d768_L3_r20_qknorm']
    t_bpe = (math.log(op_bpe['C_proxy']) - math.log(tft_512['C_proxy'])) / (
        math.log(tft_768['C_proxy']) - math.log(tft_512['C_proxy'])
    )
    tft_bpe_loglin = tft_512['bpb'] + t_bpe * (tft_768['bpb'] - tft_512['bpb'])

    # Paired L=3 byte gaps
    paired_gaps = [
        ('320x3 vs 384x3', by_arm['fw_d320_L3_r20_v11']['bpb'] - by_arm['tfb_d384_L3_r20_rope_qknorm']['bpb']),
        ('512x3 vs 640x3 (3-seed mean)', by_arm['fw_d512_L3_r20_v11']['bpb'] - by_arm['tfb_d640_L3_r20_rope_qknorm']['mean_3seed_bpb']),
        ('512x3 vs 640x3 (seed 42)', by_arm['fw_d512_L3_r20_v11']['bpb'] - by_arm['tfb_d640_L3_r20_rope_qknorm']['bpb']),
        ('768x3 vs 960x3', by_arm['fw_d768_L3_r20_v11']['bpb'] - by_arm['tfb_d960_L3_r20_rope_qknorm']['bpb']),
        ('1024x3 vs 1280x3', by_arm['fw_d1024_L3_r20_v11']['bpb'] - by_arm['tfb_d1280_L3_r20_rope_qknorm']['bpb']),
    ]

    derived = {
        'target_tf_byte_1280x3': {
            'C_proxy': tf_1280['C_proxy'],
            'bpb': tf_1280['bpb'],
        },
        'direct_loglinear_interp_768_1024': {
            'C_opera': C_op_loglin,
            'ratio': ratio_loglin,
        },
        'full_4pt_power_law_fit': {
            'C_opera': C_op_fit,
            'ratio': ratio_full_fit,
        },
        'leave_one_rung_out': loo,
        'leave_one_rung_out_min_ratio': min(x['ratio'] for x in loo),
        'leave_one_rung_out_max_ratio': max(x['ratio'] for x in loo),
        'uninterpolated_768_vs_1280_ratio': uninterp_ratio,
        'depth_384x6_vs_L3_fit': {
            'C_proxy': op_384x6['C_proxy'],
            'L3_fit_bpb': l3_pred_at_384x6,
            'seed42_bpb': op_384x6['bpb'],
            'mean_3seed_bpb': op_384x6['mean_3seed_bpb'],
            'delta_mean_3seed_vs_fit': op_384x6['mean_3seed_bpb'] - l3_pred_at_384x6,
        },
        'opera_bpe_vs_tf_bpe': {
            'C_opera_bpe': op_bpe['C_proxy'],
            'opera_bpe_bpb': op_bpe['bpb'],
            'tf_bpe_5pt_fit_bpb': tft_bpe_fit,
            'delta_vs_fit': op_bpe['bpb'] - tft_bpe_fit,
            'tf_bpe_loglinear_512_768_bpb': tft_bpe_loglin,
            'delta_vs_loglinear': op_bpe['bpb'] - tft_bpe_loglin,
        },
        'paired_L3_byte_gaps': [{'pair': k, 'delta_bpb': v} for k, v in paired_gaps],
        'prior_baseline_opera_quat': {
            'params': 384800000,
            'D_units': 7696000000,
            'C_proxy': 6.0 * 384800000 * 7696000000,
            'bpb': 1.2279,
            'C_ratio_vs_opera_1024x3': (6.0 * 384800000 * 7696000000) / op_1024['C_proxy'],
        },
    }

    out_json = os.path.join(HERE, 'v11_scaling_fits.json')
    payload = {
        'batch': BATCH,
        'ratio': RATIO,
        'fit_method': 'experiments.ladder.fit_power_law (400-pt E grid + log-log OLS)',
        'pools': POOLS,
        'rungs': rows,
        'power_law_fits': fits,
        'derived_comparisons': derived,
    }
    with open(out_json, 'w') as f:
        json.dump(payload, f, indent=2)
    print('wrote', out_json)

    # Render Figure 5 (Okabe-Ito palette matching original paper plot)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    STYLE = {
        'opera_v11':       ('#0072B2', 'o', '-',  'OPERA-Byte (bytes, L=3)'),
        'opera_v11_depth': ('#0072B2', '^', '',   'OPERA-Byte depth (384x6)'),
        'gdnotree':        ('#E69F00', 'X', '-.', 'OPERA w/o Tree (tree=off, P=32)'),
        'gdnotree_depth':  ('#E69F00', 'v', '',   'OPERA w/o Tree depth (384x6)'),
        'tf_byte':         ('#D55E00', 's', '--', 'Transformer-Byte (RoPE+QKNorm+Muon)'),
        'tf_tok':          ('#CC79A7', 'P', ':',  'Transformer-BPE (RoPE+QKNorm+Muon)'),
        'opera_v10tok':    ('#56B4E9', '*', '',   'OPERA-BPE control (512x3)'),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    all_C = [p['C_proxy'] for p in rows]
    cg = np.logspace(math.log10(min(all_C)) - 0.1, math.log10(max(all_C)) + 0.15, 200)
    for g in ('opera_v11', 'opera_v11_depth', 'gdnotree', 'gdnotree_depth',
              'tf_byte', 'tf_tok', 'opera_v10tok'):
        pts = sorted(groups[g], key=lambda x: x['C_proxy'])
        col, mk, ls, lbl = STYLE[g]
        ms = 10 if mk == '*' else 7
        ax1.plot([p['C_proxy'] for p in pts], [p['bpb'] for p in pts],
                 mk, color=col, ms=ms, label=lbl, zorder=4)
        ax2.plot([p['params'] / 1e6 for p in pts], [p['bpb'] for p in pts],
                 mk, color=col, ms=ms, label=lbl, zorder=4)
        if ls and g in fits:
            fit = fits[g]
            ax1.plot(cg, fit['E'] + fit['A'] * (cg ** (-fit['alpha'])),
                     ls=ls, color=col, lw=1.6, alpha=0.85)

    for ax, xl, ti in (
        (ax1, r'Dense Compute Proxy $C_{\mathrm{proxy}} = 6 N D_{\mathrm{units}}$',
         '5-Architecture Scaling vs. Dense Compute Proxy'),
        (ax2, r'Total Parameters $N$ (Millions)',
         'Parameter Efficiency & Byte-vs-BPE'),
    ):
        ax.set_xscale('log')
        ax.set_xlabel(xl)
        ax.set_title(ti)
        ax.grid(alpha=0.25, which='both')
    ax1.set_ylabel('FineWeb-Edu Held-out BPB (lower is better)')
    ax1.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    out_png = os.path.join(HERE, 'v11_scaling_5family.png')
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print('wrote', out_png)

    # Print summary for verification
    print('\nPower-law fits:')
    for k, v in fits.items():
        print(f"  {k:10s}: E={v['E']:.6f}  A={v['A']:.6f}  alpha={v['alpha']:.6f}  rmse={v['rmse']:.6f}  n={v['n']}")
    print('\nDerived ratios:')
    print(f"  Direct log-linear (768x3..1024x3): {ratio_loglin:.4f}x")
    print(f"  Full 4-pt power-law fit:           {ratio_full_fit:.4f}x")
    print(f"  LOO ratio range:                   {derived['leave_one_rung_out_min_ratio']:.4f}x - {derived['leave_one_rung_out_max_ratio']:.4f}x")
    print(f"  Uninterpolated 768x3 vs 1280x3:    {uninterp_ratio:.4f}x")
    print(f"  384x6 vs L=3 fit:                  fit={l3_pred_at_384x6:.4f}, 3-seed={op_384x6['mean_3seed_bpb']:.4f}, delta={op_384x6['mean_3seed_bpb'] - l3_pred_at_384x6:+.4f}")
    print(f"  OPERA-BPE vs TF-BPE 5-pt fit:      op={op_bpe['bpb']:.4f}, fit={tft_bpe_fit:.4f}, delta={op_bpe['bpb'] - tft_bpe_fit:+.4f}")
    print(f"  OPERA-BPE vs TF-BPE log-lin:       op={op_bpe['bpb']:.4f}, lin={tft_bpe_loglin:.4f}, delta={op_bpe['bpb'] - tft_bpe_loglin:+.4f}")
    print(f"  OPERA-Quat C_proxy ratio:          {derived['prior_baseline_opera_quat']['C_ratio_vs_opera_1024x3']:.2f}x")


if __name__ == '__main__':
    main()
