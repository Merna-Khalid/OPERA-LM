"""Generate Figure 6 (2-panel 7-checkpoint 16K extrapolation & paired no-tree CI)
for the OPERA preprint directly from docs/figures/reviewer_controls_summary.json.

  python docs/figures/build_v11_extrapolation_figure.py

Writes:
  docs/figures/v11_extrapolation_16k.png
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    src_json = os.path.join(HERE, 'reviewer_controls_summary.json')
    data = json.load(open(src_json, 'r', encoding='utf-8'))
    arms = data['extrapolation_16k_bands']['arms']
    ci_data = data['paired_doc_bootstrap_95ci']
    n_docs = data['extrapolation_16k_bands']['n_docs']
    n_boot = ci_data['n_boot']

    band_keys = ['1-1024', '1025-2048', '2049-4096', '4097-8192', '8193-16384']
    x_labels = ['1-1K\n(1x)', '1K-2K\n(2x)', '2K-4K\n(4x)', '4K-8K\n(8x)', '8K-16K\n(16x)']
    xs = np.arange(len(band_keys), dtype=np.float64)

    # Okabe-Ito palette matching Figure 5 (build_v11_scaling_figure.py)
    series = [
        ('fw_d1024_L3_r20_v11',         '#0072B2', 'o', '-',  2.3, 'OPERA-Byte 1024x3 (56.4M)'),
        ('fw_d768_L3_r20_v11',          '#009E73', 's', '-',  2.0, 'OPERA-Byte 768x3 (32.0M)'),
        ('fw_d512_L3_r20_v11',          '#56B4E9', '^', '-',  1.9, 'OPERA-Byte 512x3 (14.3M)'),
        ('fw_d768_L3_r20_gdnotree',     '#E69F00', 'X', '-.', 1.8, 'OPERA w/o Tree 768x3 (32.1M)'),
        ('fw_d512_L3_r20_gdnotree',     '#CC79A7', 'v', '-.', 1.7, 'OPERA w/o Tree 512x3 (14.4M)'),
        ('tfb_d1280_L3_r20_rope_qknorm', '#D55E00', 'D', '--', 2.0, 'Transformer-Byte RoPE 1280x3 (59.7M)'),
        ('tfb_d960_L3_r20_rope_qknorm', '#7F3C8D', 'P', ':',  1.9, 'Transformer-Byte RoPE 960x3 (33.7M)'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Panel (a): Held-out BPB across 5 dyadic bands for all 7 checkpoints
    for arm_key, col, mk, ls, lw, lbl in series:
        ys = [arms[arm_key]['bands'][b] for b in band_keys]
        ax1.plot(xs, ys, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0,
                 color=col, label=lbl, zorder=4 if 'v11' in arm_key else 3)

    ax1.axvline(0.5, color='#333333', linestyle='--', linewidth=1.2, alpha=0.85)
    ax1.text(0.56, 3.53, 'Extrapolation (> 1,024 B)\nUnseen tree levels 11..14',
             fontsize=7.6, color='#333333', va='top', ha='left')
    ax1.set_xticks(xs)
    ax1.set_xticklabels(x_labels, fontsize=8.8)
    ax1.set_xlabel('Evaluation Context Band (bytes, trained at T = 1,024)', fontsize=9.2)
    ax1.set_ylabel('Held-Out Bits per Byte (BPB, lower is better)', fontsize=9.2)
    ax1.set_title('(a) 16K Extrapolation: All 7 Evaluated Checkpoints', fontsize=10.5, fontweight='bold', pad=8)
    ax1.set_ylim(1.00, 3.62)
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(0.01, 0.80),
               framealpha=0.94, edgecolor='#cccccc')

    # Panel (b): Paired per-document bootstrap difference (OPERA-Byte minus OPERA w/o Tree)
    pair_specs = [
        ('d512', '#56B4E9', '^', -0.06, '512x3 (14.3M vs. 14.4M)'),
        ('d768', '#009E73', 's', +0.06, '768x3 (32.0M vs. 32.1M)'),
    ]
    ax2.axhline(0.0, color='#222222', linestyle='--', linewidth=1.2, alpha=0.85,
                label='Parity (0.000 BPB)')
    ax2.axvline(0.5, color='#333333', linestyle='--', linewidth=1.2, alpha=0.85)
    ax2.text(0.56, 0.0018, 'Unseen tree levels 11..14 ->',
             fontsize=7.6, color='#333333', va='bottom', ha='left')

    for key, col, mk, dx, lbl in pair_specs:
        means = np.array([ci_data[key][b]['mean'] for b in band_keys])
        los = np.array([ci_data[key][b]['ci95_lo'] for b in band_keys])
        his = np.array([ci_data[key][b]['ci95_hi'] for b in band_keys])
        yerr = np.vstack([means - los, his - means])
        ax2.errorbar(xs + dx, means, yerr=yerr, fmt=mk + '-', color=col,
                     linewidth=2.0, markersize=6.5, capsize=4.0, capthick=1.3,
                     label=lbl, zorder=4)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(x_labels, fontsize=8.8)
    ax2.set_xlabel('Evaluation Context Band (bytes, trained at T = 1,024)', fontsize=9.2)
    ax2.set_ylabel(r'$\Delta$ BPB (OPERA-Byte $-$ OPERA w/o Tree)', fontsize=9.2)
    ax2.set_title(
        f'(b) Paired Tree Gain ({n_boot:,} Resamples, n = {n_docs} Docs, 95% CI)',
        fontsize=10.5, fontweight='bold', pad=8,
    )
    ax2.set_ylim(-0.0155, 0.0032)
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=8.0, loc='lower right', framealpha=0.94, edgecolor='#cccccc')

    fig.suptitle(
        'Zero-Shot 16,384-Byte Extrapolation on 128 Identical Held-Out FineWeb-Edu Documents',
        fontsize=11.8, fontweight='bold', y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.15, wspace=0.21)

    out_png = os.path.join(HERE, 'v11_extrapolation_16k.png')
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print('wrote', out_png)


if __name__ == '__main__':
    main()
