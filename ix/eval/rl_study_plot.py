"""Render 3-panel publication figure for P2-a GRPO Reward-Hacking vs. Verifiable RL study."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ix.obs.runtime import ROOT, read_json

OUT = ROOT / 'outputs/v4_p2a'


def render_figure(data: dict[str, Any], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=180)
    traj = data['trajectories']
    colors = {
        'grpo_unweighted': '#d62728',
        'grpo_invfreq_kl': '#1f77b4',
        'verifiable_dpo': '#2ca02c',
    }
    labels = {
        'grpo_unweighted': 'GRPO (Unweighted Acc)',
        'grpo_invfreq_kl': 'Dr.GRPO (InvFreq + KL)',
        'verifiable_dpo': 'Verifiable DPO (InvFreq)',
    }

    # Panel A: Majority-class (class_5) prediction share & Dev Macro-F1
    ax = axes[0]
    true_prior_c5 = data['train_prior'][5] * 100.0
    ax.axhline(true_prior_c5, color='#666666', linestyle='--', linewidth=1.1,
               label=f'Train class_5 prior ({true_prior_c5:.1f}%)')
    for key in ('grpo_unweighted', 'grpo_invfreq_kl', 'verifiable_dpo'):
        xs = [r['epoch'] for r in traj[key]]
        ys = [r['dev_class5_share'] * 100.0 for r in traj[key]]
        ax.plot(xs, ys, color=colors[key], linewidth=2.0, label=labels[key])
    ax.set_title('A. Majority-Class Share (Reward-Hacking Monitor)')
    ax.set_xlabel('RL Optimization Epoch')
    ax.set_ylabel('Predicted class_5 Proportion (%)')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc='best', frameon=False)

    # Panel B: Policy Entropy & KL Divergence vs Step
    ax = axes[1]
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    for key in ('grpo_unweighted', 'grpo_invfreq_kl', 'verifiable_dpo'):
        xs = [r['epoch'] for r in traj[key]]
        ent = [r['dev_entropy'] for r in traj[key]]
        kl = [r['dev_kl_from_ref'] for r in traj[key]]
        ax.plot(xs, ent, color=colors[key], linewidth=2.0, label=f'{labels[key]} Entropy')
        ax2.plot(xs, kl, color=colors[key], linewidth=1.3, linestyle=':')
    ax.set_title('B. Policy Entropy (Solid) & KL vs. Ref (Dotted)')
    ax.set_xlabel('RL Optimization Epoch')
    ax.set_ylabel('Policy Entropy H(pi) [nats]')
    ax2.set_ylabel('KL(pi || pi_ref) [nats]')
    ax.set_ylim(0.05, 0.55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc='upper right', frameon=True, framealpha=0.88, edgecolor='none')

    # Panel C: Frozen cluster_test (N=871, 44 unseen videos) Macro-F1 + 95% CI
    ax = axes[2]
    order = [
        ('sft_standard', 'SFT\nStandard', '#7f7f7f'),
        ('sft_balanced_tau', 'SFT-Bal\n+ tau', '#9467bd'),
        ('grpo_unweighted', 'GRPO\nUnweighted', '#d62728'),
        ('grpo_invfreq_kl', 'Dr.GRPO\nInvFreq+KL', '#1f77b4'),
        ('verifiable_dpo', 'Verifiable\nDPO', '#2ca02c'),
    ]
    xs = np.arange(len(order))
    means = [data['test_results'][k]['macro_f1'] * 100.0 for k, _, _ in order]
    lo = [means[i] - data['test_results'][k]['macro_f1_ci95'][0] * 100.0
          for i, (k, _, _) in enumerate(order)]
    hi = [data['test_results'][k]['macro_f1_ci95'][1] * 100.0 - means[i]
          for i, (k, _, _) in enumerate(order)]
    bars = ax.bar(xs, means, yerr=[lo, hi], capsize=4,
                  color=[c for _, _, c in order], alpha=0.88, width=0.62)
    for idx, (bar, val) in enumerate(zip(bars, means)):
        ax.text(bar.get_x() + bar.get_width() / 2, val + hi[idx] + 1.0, f'{val:.1f}%',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=8.5)
    ax.set_ylim(0, max(m + h for m, h in zip(means, hi)) + 8)
    ax.set_title('C. Frozen cluster_test Macro-F1 (N=871, 95% CI)')
    ax.set_ylabel('Macro-F1 (%)')
    ax.grid(axis='y', alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main() -> None:
    data = read_json(OUT / 'rl_study_results.json')
    out_png = render_figure(data, OUT / 'grpo_reward_hacking_curves.png')
    print('Rendered:', out_png)


if __name__ == '__main__':
    main()
