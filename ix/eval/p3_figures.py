"""Render publication-grade figures for P3-a (Rig-Invariant Fusion) and P3-b (ActionFormer-lite)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ix.obs.runtime import ROOT, read_json

P3A_OUT = ROOT / 'outputs/v4_p3a'
P3B_OUT = ROOT / 'outputs/v4_p3b'


def render_p3a_figure(data: dict[str, Any], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=180)

    # Panel A: Unseen Rig-Cluster Holdout (cluster_test N=871, 44 videos / 7 unseen rigs)
    ax = axes[0]
    c_arms = data['cluster']['arms']
    items = [
        ('P0-2 Champion\n(TRGB8 H1)', 44.81, 40.43, 49.18, '#7f7f7f'),
        ('Arm 0\nTRGB8 Rich', c_arms['arm0_trgb8_rich']['test']['macro_f1'] * 100,
         c_arms['arm0_trgb8_rich']['test']['macro_f1_ci95'][0] * 100,
         c_arms['arm0_trgb8_rich']['test']['macro_f1_ci95'][1] * 100, '#9e9e9e'),
        ('Arm 1\nDual Raw', c_arms['arm1_dual_raw']['test']['macro_f1'] * 100,
         c_arms['arm1_dual_raw']['test']['macro_f1_ci95'][0] * 100,
         c_arms['arm1_dual_raw']['test']['macro_f1_ci95'][1] * 100, '#8c564b'),
        ('Arm 2\nVid-Centered', c_arms['arm2_trgb8_vid_centered']['test']['macro_f1'] * 100,
         c_arms['arm2_trgb8_vid_centered']['test']['macro_f1_ci95'][0] * 100,
         c_arms['arm2_trgb8_vid_centered']['test']['macro_f1_ci95'][1] * 100, '#1f77b4'),
        ('Arm 3\nDual+VC+Flow', c_arms['arm3_dual_vid_centered_flow']['test']['macro_f1'] * 100,
         c_arms['arm3_dual_vid_centered_flow']['test']['macro_f1_ci95'][0] * 100,
         c_arms['arm3_dual_vid_centered_flow']['test']['macro_f1_ci95'][1] * 100, '#17becf'),
        ('Arm 6 (Ours)\n5-Seed Ens.',
         c_arms['arm6_dev_winner_5seed_ensemble']['test']['macro_f1'] * 100,
         c_arms['arm6_dev_winner_5seed_ensemble']['test']['macro_f1_ci95'][0] * 100,
         c_arms['arm6_dev_winner_5seed_ensemble']['test']['macro_f1_ci95'][1] * 100, '#2ca02c'),
    ]
    xs = np.arange(len(items))
    vals = [r[1] for r in items]
    lo = [r[1] - r[2] for r in items]
    hi = [r[3] - r[1] for r in items]
    bars = ax.bar(xs, vals, yerr=[lo, hi], capsize=4, color=[r[4] for r in items], width=0.62)
    ax.axhline(44.81, color='#555555', linestyle='--', linewidth=1.0, alpha=0.7)
    for i, (bar, v) in enumerate(zip(bars, vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + hi[i] + 1.0, f'{v:.2f}%',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in items], fontsize=8.0)
    ax.set_ylim(0, max(v + h for v, h in zip(vals, hi)) + 8)
    ax.set_ylabel('Macro-F1 (%)')
    ax.set_title('A. Unseen Rig-Cluster Holdout (cluster_test N=871, p=1.4e-4)')
    ax.grid(axis='y', alpha=0.25)

    # Panel B: Official External Observable Subset (N=504, completely unseen hospital domain)
    ax = axes[1]
    o_arms = data['official']['arms']
    o_items = [
        ('P0-2 Champion\n(TRGB8 H1)', 15.14, '#7f7f7f'),
        ('Arm 0\nTRGB8 Rich', o_arms['arm0_trgb8_rich']['test_observable_504']['macro_f1'] * 100,
         '#9e9e9e'),
        ('Arm 1\nDual Raw', o_arms['arm1_dual_raw']['test_observable_504']['macro_f1'] * 100,
         '#d62728'),
        ('Arm 2 (Ours)\nVid-Centered',
         o_arms['arm2_trgb8_vid_centered']['test_observable_504']['macro_f1'] * 100, '#2ca02c'),
        ('Arm 6\n5-Seed Ens.',
         o_arms['arm6_dev_winner_5seed_ensemble']['test_observable_504']['macro_f1'] * 100,
         '#1f77b4'),
    ]
    oxs = np.arange(len(o_items))
    ovals = [r[1] for r in o_items]
    obars = ax.bar(oxs, ovals, color=[r[2] for r in o_items], width=0.58)
    ax.axhline(15.14, color='#555555', linestyle='--', linewidth=1.0, alpha=0.7)
    for bar, v in zip(obars, ovals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f'{v:.2f}%',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax.set_xticks(oxs)
    ax.set_xticklabels([r[0] for r in o_items], fontsize=8.5)
    ax.set_ylim(0, max(ovals) + 4.5)
    ax.set_ylabel('Macro-F1 (%)')
    ax.set_title('B. Official External Observable Subset (N=504)')
    ax.grid(axis='y', alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def render_p3b_figure(data: dict[str, Any], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=180)
    cmp = data['comparison_vs_p1b']
    methods = [
        ('flow', 'Optical Flow\n(P1-b)', '#bcbd22'),
        ('raw', 'Raw Sliding H1\n(P1-b)', '#7f7f7f'),
        ('smooth', 'Smoothed+SoftNMS\n(P1-b)', '#1f77b4'),
        ('actionformer_lite_p3b', 'ActionFormer-lite\n(P3-b Ours)', '#2ca02c'),
    ]

    # Panel A: 5-class mAP @ tIoU 0.3 / 0.5 / 0.7
    ax = axes[0]
    metrics = ['mAP@0.3', 'mAP@0.5', 'mAP@0.7']
    x = np.arange(len(metrics))
    w = 0.19
    for idx, (key, label, color) in enumerate(methods):
        vals = [cmp[key][m] * 100.0 for m in metrics]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=color, alpha=0.9)
        for bar, v in zip(bars, vals):
            if v >= 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f'{v:.1f}',
                        ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9.5)
    ax.set_ylabel('5-Class mAP (%)')
    ax.set_title('A. Long-Video 5-Class Action Detection (44 Videos / 449 GT)')
    ax.legend(fontsize=8, loc='upper right', frameon=True, framealpha=0.88, edgecolor='none')
    ax.grid(axis='y', alpha=0.25)

    # Panel B: Class-Agnostic Proposal mAP@0.3 / @0.5 & Macro-AR
    ax = axes[1]
    b_metrics = [('proposal_mAP@0.3', 'Prop mAP@0.3'),
                 ('proposal_mAP@0.5', 'Prop mAP@0.5'),
                 ('macro_ar', '5-Class Macro-AR')]
    xb = np.arange(len(b_metrics))
    for idx, (key, label, color) in enumerate(methods):
        vals = [cmp[key][m] * 100.0 for m, _ in b_metrics]
        bars = ax.bar(xb + (idx - 1.5) * w, vals, width=w, label=label, color=color, alpha=0.9)
        for bar, v in zip(bars, vals):
            if v >= 1.0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f'{v:.1f}',
                        ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in b_metrics], fontsize=9.5)
    ax.set_ylabel('Score (%)')
    ax.set_title('B. Proposal Localization Quality & Macro-AR (cluster_test)')
    ax.grid(axis='y', alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main() -> None:
    if (P3A_OUT / 'fusion_results.json').is_file():
        p = render_p3a_figure(read_json(P3A_OUT / 'fusion_results.json'),
                              P3A_OUT / 'p3a_rig_invariant_ablation.png')
        print('Rendered:', p)
    if (P3B_OUT / 'detector_results.json').is_file():
        p = render_p3b_figure(read_json(P3B_OUT / 'detector_results.json'),
                              P3B_OUT / 'p3b_actionformer_vs_p1b.png')
        print('Rendered:', p)


if __name__ == '__main__':
    main()
