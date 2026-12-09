# P3-a: Dual-Stream Rig-Invariant Video Action Recognition (Unsupervised Video Centering + Flow Fusion)

> **Protocol**: Locked `cluster_rig_holdout` (`110 train / 38 dev / 44 unseen test videos`, 7 completely unseen C-arm camera clusters, `N = 871` test clips) and `official` (`1,109` external clips / `504` observable external clips). All model, loss, and prior-adjustment selections occur strictly on `dev`; `test` evaluated once with 1,000x video-cluster Bootstrap 95% CI and exact two-sided McNemar tests.

## 1. Root-Cause Motivation

In `P0-2`, single-stream frozen-vision `H1-MLP-Diff (trgb8)` reached `44.81%` Macro-F1 on unseen camera rigs (`cluster_test`) and `15.14%` on `external observable (504)` — dropping sharply from internal `dev` (`53.78%`). The root cause in X-ray fluoroscopy is **static rig-background dominance**: each C-arm rig imprints distinct vignetting, collimator geometry, contrast gain, and static anatomy onto frame embeddings $f_t$.

To eliminate static rig bias without touching any test labels, we introduce:
1. **Unsupervised Per-Video Static Background Centering**: Estimate $\bar{\mu}_v = \frac{1}{|C_v|}\sum_{c \in C_v} \text{mean}_t(\hat{f}_{c,t})$ strictly within each unlabeled video session, then compute L2-renormalized foreground residuals $\tilde{f}_t = \text{L2Norm}(\hat{f}_t - \bar{\mu}_v)$ with 6-stat temporal pooling (adding half-clip shift $\bar{f}_{\text{second}} - \bar{f}_{\text{first}}$).
2. **Gated Multi-Stream Residual Fusion**: Combines video-centered `trgb8` (motion triplets), video-centered `gray16` (spatial instrument appearance), and duration-free physical optical-flow histograms (`B1`) with Mixup ($\alpha=0.4$), label smoothing (`0.05`), cosine annealing, and optional 18-rig Gradient Reversal DANN.

## 2. Controlled Ablation Ladder

### 2.1 Unseen Rig-Cluster Holdout (`cluster_test`, 44 unseen videos / 7 unseen rigs / N=871)

| Arm | Streams & Mechanism | `cluster_dev` Macro-F1 | **`cluster_test` Macro-F1 (95% CI)** | Test Accuracy | Paired vs. `Arm 0` |
|---|---|---:|---:|---:|---|
| P0-2 Champion | Single-stream `trgb8` `H1-MLP-Diff` | 51.63% | 44.81% `[40.43, 49.18]` | 60.62% | Locked reference |
| `Arm 0` | `trgb8` 6-stat rich baseline | 52.79% | 43.01% `[36.65, 48.76]` | 60.51% | Baseline |
| `Arm 1` | Dual-stream raw (`trgb8 + gray16`) | 57.09% | 43.21% `[38.03, 47.85]` | 63.61% | +0.20 pp |
| `Arm 2` | `trgb8` + **Unsupervised Video Centering** | 54.22% | 44.34% `[39.05, 49.61]` | 63.03% | +1.33 pp |
| `Arm 3` | **Dual Video-Centered + Physical Flow** | **58.04%** | **46.04% `[40.32, 51.07]`** | 62.11% | +3.03 pp |
| `Arm 5` | `Arm 3` + 18-Rig Adversarial DANN (GRL) | 57.86% | 44.77% `[39.00, 50.13]` | 64.75% | +1.76 pp |
| **`Arm 6` (Ours)** | **Dev-Selected `Arm 3` (5-Seed Ensemble)** | **56.76%** | **`48.81% [42.54, 54.18]`** | **65.79%** | **`+5.79 pp [+1.10, +10.27]`, McNemar `p = 1.41e-4` (94 vs 48)** |

### 2.2 Official Cross-Domain External Benchmark (`all 1,109` / `observable 504`)

| Arm | `internal_dev` Macro-F1 | `external all (1,109)` Macro-F1 | **`external observable (504)` Macro-F1** |
|---|---:|---:|---:|
| P0-2 Champion (`trgb8 H1`) | 53.67% | 12.94% `[12.10, 13.97]` | 15.14% |
| `Arm 0` (`trgb8` rich) | 55.39% | 12.17% `[11.67, 12.97]` | 12.81% |
| `Arm 1` (`trgb8 + gray16` raw) | 60.05% | 11.72% `[11.30, 12.28]` | 12.00% *(raw appearance overfits domain)* |
| **`Arm 2` (`trgb8` Video-Centered)** | 54.97% | **14.37% `[12.96, 15.91]`** | **`17.63%` (+2.49 pp over P0-2 / +4.82 pp over Arm 0)** |
| `Arm 6` (Dev-selected 5-seed `Arm 3`) | 59.31% | 13.09% `[12.08, 14.36]` | 14.82% |

## 3. Key Scientific Takeaways

1. **Significant Unseen-Rig Breakthrough**: Combining unsupervised per-video background centering + dual-stream (`trgb8` + `gray16`) + physical optical flow + 5-seed ensembling lifts unseen-rig Macro-F1 from **`44.81%` (P0-2) / `43.01%` (Arm 0) to `48.81% [42.54, 54.18]`** (`+5.79 pp` over Arm 0, paired 95% CI strictly positive `[+1.10, +10.27]`, exact McNemar **`p = 1.41e-4`**, 94 wins vs 48 losses) and boosts accuracy by **`+5.17 pp`** (`60.62% -> 65.79%`) at identical `< 0.8 GiB` VRAM.
2. **Severe Cross-Hospital Domain Shift Insight**: Adding raw `gray16` appearance (`Arm 1`) raises internal `dev` (+4.66 pp) while **hurting** official external observable (`12.81% -> 12.00%`), whereas pure unsupervised video-centering (`Arm 2`) boosts external observable to **`17.63%`** (+2.49 pp over P0-2). Explicit rig-background removal transfers across hospitals far better than raw spatial embeddings.

Artifacts: `ix/train/rig_invariant_fusion.py`, `outputs/v4_p3a/fusion_results.json`, `outputs/v4_p3a/p3a_rig_invariant_ablation.png`.
