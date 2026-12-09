# P2-a: Visual GRPO Reward-Hacking & Verifiable-DPO Controlled Study

> **Protocol**: Locked `cluster_rig_holdout` (`cluster_train`: 110 videos / 2,394 clips; `cluster_dev`: 38 videos / 802 clips; `cluster_test`: 44 unseen videos / 871 clips). Representation: frozen `trgb8` `TemporalDiffPool` (`D=12,800`), scaler fit strictly on `cluster_train`. All hyperparameters selected strictly on `cluster_dev`; `cluster_test` evaluated once with 1,000x video-cluster Bootstrap 95% CI and exact two-sided McNemar tests.

## 1. Motivation & Experimental Controls

Under severe class imbalance (`class_5` accounts for 49.4% of `cluster_train` clips), applying standard reinforcement learning with raw accuracy rewards risks **majority-class reward hacking** (pushing predicted `class_5` share upward while eroding minority-class recall and Macro-F1). Furthermore, per-prompt standard-deviation normalization in standard GRPO (`(r - mean) / std`) mathematically cancels any constant per-sample class weight `w_{y_i}`.

To test both phenomena empirically from the exact same `SFT-Standard` reference policy (`H1-MLP-Diff`, seed=42), we compare five controlled arms:

1. **`SFT-Standard`**: Reference cross-entropy policy ($\pi_{\text{ref}}$).
2. **`SFT-Balanced + tau`**: Class-weighted cross-entropy + dev-selected prior adjustment.
3. **`GRPO-Unweighted` (Reward-Hacking Control)**: Group size $G=8$, clipped surrogate ($\epsilon=0.2$, 2 PPO epochs), raw binary accuracy reward, low KL ($\beta=0.005$).
4. **`Dr.GRPO-InvFreq-KL`**: Variance-free mean-centered advantage weighted by bounded train-only inverse class frequencies ($w_c \in [0.25, 4.0]$) plus KL regularization ($\beta \in \{0.05, 0.15\}$).
5. **`Verifiable-DPO`**: On-policy self-sampled hard negatives ($a^- \sim \pi_{\text{ref}}(\cdot|x), a^- \neq y^*$) with inverse-frequency pair weighting ($\beta \in \{0.1, 0.3, 0.5\}$).

## 2. Empirical Results

### 2.1 Reward-Hacking Trajectory on `cluster_dev` (802 clips)

| Arm | Epoch 0 Dev Macro-F1 | Peak / Worst Dev Macro-F1 | `class_5` Share (Ep 0 -> Peak -> Final) | Entropy $H(\pi)$ (Ep 0 -> 35) | KL vs. $\pi_{\text{ref}}$ (Ep 35) |
|---|---:|---:|---|---:|---:|
| `GRPO-Unweighted` | 50.05% | Peak 50.05% / **Worst 41.15% (-8.90 pp)** | `54.61% -> 60.10% (+5.49 pp) -> 48.50%` | `0.468 -> 0.215` | `0.507` |
| `Dr.GRPO-InvFreq-KL` ($\beta=0.05$) | 50.05% | Peak 50.05% (Ep 0) / Ep 20 `48.36%` | `54.61% -> 57.36% -> 55.24%` | `0.468 -> 0.205` | `0.347` |
| **`Verifiable-DPO`** ($\beta=0.3$) | 50.05% | **Peak 52.63% (+2.58 pp, Ep 30)** | `54.61% -> 56.86% -> 54.61%` | `0.468 -> 0.095` | `0.425` |

- **Reward hacking confirmed (`majority_collapse_observed = true`)**: Within 5 epochs of unweighted GRPO, predicted `class_5` proportion spiked **+5.49 pp** (`54.61% -> 60.10%`) while `dev` Macro-F1 collapsed **-7.64 pp** (worst drop **-8.90 pp**), even as raw dev accuracy barely changed (`66.46% -> 65.09%`).
- **KL + Dr.GRPO weighting mitigated the early collapse**, capping KL at `0.347` vs `0.507`, though under strict `dev` early stopping it did not surpass `SFT-Standard` Epoch 0 (`50.05%`) and honestly retained Epoch 0.
- **Verifiable On-Policy DPO** achieved the clearest dev improvement (**50.05% -> 52.63%, +2.58 pp**; dev Accuracy **66.46% -> 69.45%**) without `class_5` surge.

### 2.2 Single Locked Evaluation on Frozen `cluster_test` (N=871, 44 unseen videos)

| Arm | Test Macro-F1 (95% Video-Cluster CI) | Test Accuracy | `class_5` Share | Paired $\Delta$ Macro-F1 vs. `SFT-Std` (95% CI) | Exact McNemar $p$ |
|---|---:|---:|---:|---:|---:|
| `SFT-Standard` | 43.18% `[37.93, 47.63]` | 62.23% | 60.16% | Baseline | — |
| `SFT-Balanced + tau` | 42.86% `[38.50, 47.05]` | 57.52% | 45.69% | -0.32 pp | — |
| `GRPO-Unweighted` (Ep 35) | 44.81% `[39.74, 49.20]` | 62.11% | 54.42% | +1.63 pp `[-1.75, +5.00]` | `1.000` (60 vs 61) |
| `Dr.GRPO-InvFreq-KL` (Dev-locked Ep 0) | 43.18% `[37.93, 47.63]` | 62.23% | 60.16% | 0.00 pp `[0.00, 0.00]` | `1.000` |
| **`Verifiable-DPO`** (Dev-locked Ep 30) | **44.03% `[38.70, 48.78]`** | **61.54%** | **54.76%** | **+0.85 pp `[-2.08, +3.90]`** | `0.631` vs Std / **`0.0020`** vs Bal (79 vs 44) |

## 3. Honest Scientific Conclusions & Methodological Caveats

1. **Why we do NOT claim `GRPO-Unweighted` "won"**: Although the final Epoch-35 checkpoint of unweighted GRPO landed at `44.81%` on `cluster_test`, its `dev` Macro-F1 was **4.05 pp worse** than `SFT-Standard` (45.99% vs 50.05%), and its paired 95% CI vs `SFT-Standard` spans zero (`[-1.75, +5.00]`, exact McNemar `p = 1.000` with 60 wins vs 61 losses). Cherry-picking a dev-degraded run on test noise would violate scientific discipline.
2. **Where Verifiable DPO genuinely helps**: Against `SFT-Balanced + tau`, `Verifiable-DPO` improves unseen-cluster accuracy by **+4.02 pp** (`57.52% -> 61.54%`, McNemar `p = 0.0020`, 79 wins vs 44 losses) while raising Macro-F1 (`42.86% -> 44.03%`). Against `SFT-Standard`, the +0.85 pp test Macro-F1 gain is positive on both `dev` (+2.58 pp) and `test` (+0.85 pp) though the test 95% CI still spans zero (`[-2.08, +3.90]`), reflecting the statistical sample size of 44 unseen test videos.
3. **Production decision**: Frozen-vision temporal heads remain bounded primarily by visual representation & cross-rig domain shift rather than post-training loss tricks; RL/DPO on fixed embeddings is a clean diagnostic & modest regularizer, not a substitute for richer visual pretraining.

Artifacts: `outputs/v4_p2a/rl_study_results.json`, `outputs/v4_p2a/grpo_reward_hacking_curves.png`.
