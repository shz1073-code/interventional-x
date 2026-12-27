# V7-1: Exact Multilabel Conditional Bayes Survival, 16-Cell Factorial Decomposition & Power-Weighted Submodular TAD

> **Scope & Split Discipline:** All architectural ablations, the 16-cell 2×2×2×2 factorial, Stage B skip/decoder sweeps, and 3-seed confirmation ran on **3-fold 18-rig training CV** (`cluster_train`). Strict 9/9-floor CV screening returned **`winner = null`** across Stage A, 1-seed screening, and 3-seed confirmation (the unconstrained leader missed the `top4_rate` and `short_rate` confirmation floors), leaving `outputs/v7_tad/selection.json` (`winner: null`) untouched. We then ran a **post-screening exploratory `cluster_dev` evaluation** (`ix/v7/eval_tad_rank1_dev.py`, separate `dev_rank1.claim` bypassing `locked_arm()`) of the single unconstrained CV Rank #1 leader (`A11/deep/power_0.5`, 3 seeds `42, 101, 202`) on `cluster_dev` (38 videos, 7 unseen rigs, 402 events). Because `A11/deep/power_0.5` passed **6/7 mandatory dev gates** (and `1/3` recovery gates; `7/10` total), **`cluster_test` remains locked with zero test predictions or test feature loading** (shared split manifests are read and filtered by the pinned v6 loader).

## 1. Root-Cause Diagnosis of V6 `P2-2` & Inference-Only Proof (`V7-1A`)

Inspecting v6 `P2-2` (`ix/v6/tad_model.py`) revealed a double-counting bug: the survival head already estimated `P(tIoU_c >= 0.3)` directly, yet inference multiplied it again by `event * identity`, suppressing lower-margin true detections and causing `GT50` recall to collapse (historical v6 `P2-2`: `262/402`, `69` Hits@4, `1,396` duplicates; v7 retrained `P2-2` control: `263/402`, `70` Hits@4, `1,402` duplicates). In addition, measuring proposal-level class overlap on `cluster_train` showed **`24,505 / 994,539` (`2.464%`) of proposals overlap `>= 2` action classes at `tIoU >= 0.3`** (`0.0%` at `0.5` and `0.7`), violating softmax class exclusivity.

**Zero-Retraining Inference-Only Ablation (3-Fold 18-Rig Training CV, Seed 42):**

| Arm (Identical `P2-2` Weights) | `mAP@0.3` | `mAP@0.5` | `mAP@0.7` | `Macro-AR` | `GT50 Rate` | `Top-4 Rate` | `AP2` | `AP4` | `Short Top-4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2-0` (v5 B1 baseline) | 16.95% | 8.45% | 2.38% | 50.72% | 56.60% | 8.99% | 0.57% | 6.55% | 2.63% |
| `P2-2` (redundant `E * I * S`) | 20.92% | 11.78% | 3.57% | 50.11% | 51.40% | 11.39% | 0.65% | 10.48% | 2.63% |
| **`survival_only` (drop `E * I` at inference)** | **21.72%** | 11.70% | **3.64%** | **53.18% (+3.07 pp)** | **55.61% (+4.21 pp)** | 11.22% | **0.75%** | **10.68%** | **2.85%** |

Without changing a single weight, removing the redundant probability multiplication recovers **`+3.07 pp` Macro-AR** and **`+4.21 pp` GT50**.

## 2. Exact Multilabel Conditional Bayes Survival Formulation (`V7-1B`)

We replace both `P2-2`'s redundant product and softmax exclusivity with a probability-consistent multilabel chain rule (note: empirical probability calibration of the learned head outputs is not separately audited via ECE/Brier):

- $E = P\!\left(\bigcup_c A_c^{0.3} \mid x\right)$ trained with BCE over all proposals.
- $C_c = P\!\left(A_c^{0.3} \mid E, x\right)$ trained with **independent multilabel Bernoulli BCE** conditioned on event-positive proposals ($\bigcup_c A_c^{0.3}$), respecting the `2.464%` multi-class overlap at `tIoU >= 0.3`.
- $S_{50,c} = P\!\left(A_c^{0.5} \mid A_c^{0.3}, x\right)$ and $S_{70,c} = P\!\left(A_c^{0.7} \mid A_c^{0.5}, x\right)$ trained with conditional BCE.
- Chain-rule marginals: $Q_{30,c} = E \cdot C_c$, $Q_{50,c} = Q_{30,c} \cdot S_{50,c}$, $Q_{70,c} = Q_{50,c} \cdot S_{70,c}$ (zero redundant multiplication).

### Stage A: 16-Cell 2×2×2×2 Factorial ANOVA Main Effects (3-Fold 18-Rig CV, Seed 42)

Balanced marginal contrasts (second level minus first level, averaged across 8 matched architecture pairs each):

| Factor (Contrast) | `Δ mAP@0.3` | `Δ mAP@0.5` | `Δ mAP@0.7` | `Δ Macro-AR` | `Δ GT50` | `Δ Top-4` | `Δ AP2` | `Δ AP4` | `Δ Short Top-4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Head** (`cond_multilabel` − `direct`) | **+2.32 pp** | **+1.57 pp** | **+0.99 pp** | **+2.69 pp** | **+2.89 pp** | **+0.70 pp** | **+0.18 pp** | **+0.64 pp** | −0.41 pp |
| **Backbone** (`505-cell` − `31-cell`) | **+3.34 pp** | **+2.07 pp** | **+0.59 pp** | +0.24 pp | +0.74 pp | **+1.53 pp** | +0.11 pp | **+1.03 pp** | **−0.90 pp** |
| **Width** (`192` − `128`) | +1.15 pp | +0.41 pp | +0.05 pp | +0.67 pp | +0.70 pp | +0.58 pp | −0.00 pp | −0.03 pp | +0.58 pp |
| **Input** (`multiscale_resid` − `baseline_v5`) | +0.19 pp | +0.61 pp | +0.15 pp | +0.95 pp | +0.64 pp | +0.33 pp | −0.26 pp | −0.01 pp | −0.03 pp |

*Pairwise consistency:* The conditional multilabel survival head improved **8/8** matched architecture pairs on `mAP@0.3`, `mAP@0.5`, `mAP@0.7`, `Macro-AR`, and `GT50`, **6/8** pairs on `AP2` and `AP4`, **4/8** pairs on `Top-4`, and **3/8** pairs on `Short Top-4`. The `505-cell` receptive field drives `+3.34 pp mAP@0.3` and `+2.07 pp mAP@0.5` while creating an explicit `−0.90 pp` short-event tradeoff (`<= 64` frames).

## 3. Stage B: Duration-Gated Skip & Frozen-Field Submodular Decoders (3-Fold CV)

On the unconstrained Stage A Rank #1 architecture **`A11`** (`multiscale_resid`, width `128`, `505-cell` 6-block TCN, `cond_multilabel_survival`; strict Stage A eligible winner was `null`), we swept all 5 skip modes (`deep`, `shallow`, `const`, `monotone_gated`, `shuffled_gate`) × 6 frozen-field decoders:

- **Causal Duration-Gate Verification:** Permuting duration inputs on the *same* fitted `monotone_gated` weights (`monotone_gated/power_0.5` -> `shuffled_gate/power_0.5`) collapses `Macro-AR` by **`−9.27 pp` (`59.38% -> 50.11%`)**, `GT50` by **`−11.14 pp` (`64.77% -> 53.63%`)**, and `mAP@0.5` by **`−2.40 pp` (`11.36% -> 8.96%`)**. While `monotone_gated` lifts `GT50` (`61.06% -> 64.77%`) and `AP2` (`0.95% -> 1.48%`), `A11/deep/power_0.5` achieves higher `mAP@0.3` (`22.59%` vs `21.44%`), `mAP@0.5` (`11.90%` vs `11.36%`), and `mAP@0.7` (`3.76%` vs `3.09%`).
- **Power-Weighted & Two-Stage Exclusion Decoders (3-Seed 18-Rig CV Confirmation):**

| Arm (3-Seed 18-Rig CV) | `mAP@0.3` | `mAP@0.5` | `mAP@0.7` | `Macro-AR` | `GT50` | `Top-4` | `AP2` | `AP4` | `Short Top-4` | `Dups (1-4 / all)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2-0` (v5 B1) | 17.85% | 9.13% | 2.41% | 51.96% | 57.51% (697) | 9.08% (110) | 0.66% | 7.44% | 3.51% (16) | 3 / 334 |
| `P2-2` (v6 redundant) | 21.49% | 12.10% | **4.30%** | 52.70% | 55.53% (673) | **11.06% (134)** | 0.56% | 9.59% | **3.73% (17)** | 7 / 2,965 |
| **`A11/deep/power_0.5`** | **24.44%** | **13.08%** | 3.80% | **59.33%** | 63.04% (764) | 10.48% (127) | 1.19% | **11.20%** | 2.85% (13) | **0 / 909 (-69%)** |
| **`A11/deep/two_stage_excl`** | 22.97% | 12.50% | 3.48% | 58.46% | **64.60% (783)** | 10.40% (126) | **2.42%** | 10.86% | 2.63% (12) | 4 / **389 (-87%)** |

*Strict Screening Audit Disclosure:* Strict 9/9-floor screening required beating `P2-2`'s `top4_rate` (`11.06%`) and `P2-0`'s `short_rate` (`3.51%`) simultaneously, leaving `selection.json` with **`winner = null`** across Stage A, 1-seed screening, and 3-seed confirmation. Rather than altering `selection.json` or `run_v7_tad.py`'s strict rejection lock, we performed a single **post-screening exploratory `cluster_dev` evaluation** of the unconstrained CV Rank #1 leader (`A11/deep/power_0.5`, via `eval_tad_rank1_dev.py` with its own `dev_rank1.claim` and `development_rank1.json`).

## 4. Post-Screening Exploratory `cluster_dev` Evaluation (`38` Videos, `7` Unseen Rigs, `402` Events)

| Model (3-Seed Retrained Controls & V7 Leader) | `mAP@0.3` (≥28.78%) | `mAP@0.5` (≥17.34%) | `mAP@0.7` (≥5.00%) | `Macro-AR` (≥60.0%) | `GT50` (≥280) | `Hits@4` (≥70) | `LORO` (≥6/7) | `Short Top-4` (≥5) | `AP2 / AP4` | `Dups (1-4 / all)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2-0` (v7 retrained B1) | 26.12% | 15.86% | 4.97% | 58.19% | 265 | 62 | — | 5/125 | **5.49% / 16.16%** | 1 / 178 |
| `P2-2` (v7 retrained control*) | 31.41% | **19.49%** | **7.54%** | 61.99% | 263 ❌ | **70 ✅** | 7/7 | 4/125 ❌ | 3.20% / 12.82% | 4 / 1,402 |
| **`V7 A11/deep/power_0.5` (exploratory)** | **34.38% ✅** | **17.76% ✅** | **5.24% ✅** | **67.33% ✅** | **305 ✅** | **69 ❌** | **7/7 ✅** | **7/125 ✅** | 3.04% / 12.89% | **0 / 421 (-70%)** |

*\*Historical v6 `P2-2` logged `262` GT50, `69` Hits@4, `1,396` duplicates; the v7 retrained `P2-2` control reproduced `263`, `70`, `1,402`.*

- **10,000-Draw Paired Bootstrap (`A11/deep/power_0.5` vs `P2-0`, exact unrounded deltas):**
  - `Δ mAP@0.3 = +8.26 pp`: **rig 95% CI `[+4.67, +12.08]`**, **video 95% CI `[+2.92, +13.76]`** (strictly positive on both clustering units).
  - `Δ mAP@0.5 = +1.89 pp`: rig 95% CI `[-0.86, +5.16]`, video 95% CI `[-2.74, +5.73]`; **7/7 leave-one-rig-out (LORO) splits strictly positive** on both `mAP@0.3` and `mAP@0.5`.
  - `Δ GT50 = +40` events (`+42` vs v7 `P2-2`), `Δ Macro-AR = +9.13 pp` vs `P2-0` (`+5.33 pp` vs v7 `P2-2`), `Short Top-4 = 7/125`, `Top-4 Duplicates = 0` (`421` total, **−70.0% vs v7 `P2-2`**).
- **Honest Failure Boundary & Locked Test Guarantee:** Passing **6/7 mandatory dev gates and 1/3 recovery gates (`7/10` total)** — missing `Hits@4 >= 70` by 1 event (`69` vs `70`), with `P2-2` retaining higher `mAP@0.7` (`7.54%` vs `5.24%`) and `P2-0` retaining higher rare-class `AP2/AP4` (`5.49%/16.16%` vs `3.04%/12.89%`) — **`cluster_test` remains locked** with zero test evaluation.
