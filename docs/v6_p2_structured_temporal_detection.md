# v6 Technical Report (Pillar 2) — Exact Rational 3-Threshold Interval Operators & Decoupled Ordered-Survival Temporal Action Detection

## 1. Development Error Audit & Motivation

Read-only error decomposition of our v5 `V3` champion (`cluster_dev`, 38 videos / 7 unseen rigs / 402 GT intervals; zero `cluster_test` access) revealed three decisive structural findings:
1. **Proposal coverage is already 100%**: the existing 29-scale grid covers `402/402` development GTs (including `125/125` short GTs) at $\mathrm{tIoU} \ge 0.7$.
2. **Duplicate suppression has limited headroom at `@0.5`**: a ground-truth duplicate-removal oracle raises `V3` `mAP@0.5` by only `+0.35 pp` (`15.84% -> 16.19%`), though it recovers `+3.44 pp` on `mAP@0.3` (`26.12% -> 29.56%`).
3. **Top-budget errors are localization and class recognition**: in Top-4 per video (`152` predictions), `65/152` fail from same-class partial localization while only `1/152` is a duplicate; among `138` missed GTs at `@0.5`, `99` already have a qualifying interval under a different class.

## 2. Algorithmic Contributions (`ix/v6/tad_ops.py`, `tad_model.py`, `tad_diag.py`)

1. **Exact Rational-Threshold 1D Interval-Range Projection (`V6-2D`)**: generalizes `projection.py` to any rational threshold $\tau = n/d \in (0, 1)$ via exact integer overlap $m = \lceil n(a+b)/(n+d) \rceil$ and nested clipped boundary families, enabling exact `{0.3, 0.5, 0.7}` forward projection, exact transpose adjoint, FP64 `gradcheck`, and generalized 3-threshold `MultiThreshSubmodularDecoder` (exact singleton quality anchoring, exact positive scale invariance, exact CELF equivalence).
2. **Transversal-Matroid Exact Matching Evaluator**: exact bipartite maximum-matching rank $F_{\tau,Y}(S) = \max_{M \subseteq S \times Y} |M|$ and matching-aware marginal-gain supervision (`P2-4`), plus explicit measurement of diminishing-return violations (`34 / 3,005,755`, rate `1.13e-5`) for the learned marginal reranker.
3. **Decoupled Ordered-Survival Structured Detector (`P2-2`)**: combines multiscale temporal residual normalization (local/medium/global windows), expanded 505-cell dilated temporal receptive field (`dilations=(1,2,4,8,16,32)`), and a decoupled head separating eventness, class-balanced conditional recognition, and **structurally monotone ordered survival localization** $Q_{p,c}(0.3) \ge Q_{p,c}(0.5) \ge Q_{p,c}(0.7)$ via cumulative sigmoid products.

## 3. Strict 3-Fold Grouped Training-Rig CV Selection (`18` Training Rigs, Zero Dev Peeking)

| Arm | Description | CV `mAP@0.3` | CV `mAP@0.5` | CV `mAP@0.7` |
|---|---|---:|---:|---:|
| `P2-0` | Baseline `B1` + v5 `{0.5, 0.7}` submodular decoder | 16.95% | 8.46% | 2.38% |
| `P2-1` | Baseline `B1` + 3-threshold `{0.3, 0.5, 0.7}` decoder | 17.92% | 8.28% | 2.17% |
| **`P2-2` (CV Winner)** | **Multiscale + 505-cell RF + Decoupled Ordered-Survival + 3-thresh** | **20.92%** | **11.79%** | **3.57%** |
| `P2-3` | `P2-2` + same-event boundary-perturbation margin | 20.11% | 11.63% | 3.53% |
| `P2-4` | `P2-3` + transversal-matroid marginal supervision | 18.78% | 9.78% | 3.52% |

`P2-2` won strictly on all 3 training-rig folds (`+3.33 pp` `mAP@0.5`, `+3.97 pp` `mAP@0.3`, `+1.19 pp` `mAP@0.7` over `P2-0`) and was locked before evaluating on `cluster_dev`.

## 4. Locked `cluster_dev` Comparison (38 Unseen Videos / 7 Unseen Rigs, 3 Seeds, 10,000 Paired Bootstraps)

| Arm (3-Seed Ensemble) | `mAP@0.3` | `mAP@0.5` | `mAP@0.7` | `wAP@0.5` | `Macro-AR` | `GT50` | `GT70` | `Top-4` | Short Top-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2-0` (v5 `V3` baseline) | 26.13% | 15.82% | 4.95% | 27.45% | 58.19% | 265 | 139 | 62 | **5** |
| `P2-1` (3-thresh only) | 27.97% | 15.58% | 4.59% | 27.02% | 57.67% | 255 | 134 | 62 | 5 |
| **`P2-2` (CV-Locked)** | **32.14%** | **19.54%** | **7.60%** | **30.03%** | **61.95%** | 262 | **193** | **69** | 3 |
| `P2-4` (secondary) | 30.54% | 18.16% | 6.40% | 29.02% | 62.14% | 265 | **199** | **71** | 5 |
| `P2-4-rerank` (secondary) | 28.37% | 16.70% | 6.43% | 27.87% | **66.60%** | **289** | 190 | 62 | 4 |

**Paired 10,000-draw Bootstrap 95% CIs (`P2-2` minus `P2-0`)**:
- **`mAP@0.3`**: **`+6.02 pp`**, rig-cluster CI **`[+1.50, +12.49]` pp**, video CI `[+1.43, +10.40]` pp (**statistically significant at both rig and video levels**).
- **`mAP@0.5`**: **`+3.72 pp`**, rig-cluster CI `[-0.21, +6.51]` pp, video CI `[-0.15, +7.05]` pp. Single-seed stability jumped from `[12.23, 10.80, 13.90]%` (SD `1.55 pp`) to **`[17.35, 17.26, 17.11]%` (SD `0.12 pp`)**.
- **`mAP@0.7`**: **`+2.65 pp` (`1.54×`)**, rig-cluster CI `[-0.33, +4.78]` pp, video CI `[+0.48, +4.99]` pp.
- **Top-4 localization errors** dropped from `65 -> 50` (`-23.1%`), and `GT@0.7` hits increased from `139 -> 193` (`+38.8%`).

## 5. Honest Failure Analysis, Gate Verdict & `cluster_test` Lock

- **Pre-registered conjunction gate verdict: `passed: false` (`5/7` passed)**: `mAP@0.3 >= 28.78%` (PASS), `mAP@0.5 >= 17.34%` (PASS), `mAP@0.7 >= 5.00%` (PASS), `Macro-AR >= 60.0%` (PASS), pooled leave-one-rig-out `7/7 >= 6` (PASS), while **`GT50 = 262 < 280` (FAIL)** and **`Top-4 = 69 < 70` (FAIL)**.
- **Per-rig & per-class trade-offs**: scoring each rig independently yields `5/7` positive (`rig_010` and `rig_030` declined `-6.54 pp` and `-2.36 pp`), Class 2 AP@0.5 fell `5.29% -> 3.19%`, Class 4 AP@0.5 fell `16.15% -> 12.85%`, and short-event Top-4 hits fell `5/125 -> 3/125`.
- **Component attribution & causality**: `P2-2` bundles multiscale residuals, wider receptive field, decoupled ordered survival, and 3-threshold decoding; individual component causality remains an open ablation for v7. The architecture is offline (whole-video residuals and GroupNorm).
- **Evaluation hygiene**: because two mandatory pre-registered gates failed, **`cluster_test` remains 100% locked and untouched throughout v6**.
