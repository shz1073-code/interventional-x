# P2-b: Boundary-Aware Temporal Proposal Refinement — Controlled Ablation & Negative Result

> **Protocol**: Reuses frozen `P1-b` stride-8 `trgb8` full-video embeddings and scored probabilities (`38 cluster_dev` videos for dev ablation, `44 cluster_test` videos / `449` ground-truth intervals for comparison against P1-b `Flow / Raw / Smoothed+SoftNMS`). No test-set fitting.

## 1. Hypothesis Tested

In `P1-b`, smoothing + Soft-NMS improved 5-class `mAP@0.3` (`12.87% -> 15.43%`) and class-agnostic `Proposal mAP@0.3` (`31.26% -> 41.97%`), while reducing strict-boundary `mAP@0.7` (`0.52% -> 0.25%`) and `Macro-AR` (`31.27% -> 23.85%`). We tested four post-hoc boundary-refinement mechanisms in `ix/vision/boundary_refiner.py`:

1. **Multi-threshold waterfall without `argmax` dominance gate** (allowing overlapping multi-class proposals).
2. **Argmax-gated outer-inner raw contrast re-scoring** (scoring proposals by $\sqrt{p_{\text{peak}} \cdot \max(\bar{p}_{\text{in}}, \bar{p}_{\text{in}} - \lambda \bar{p}_{\text{out}})}$).
3. **Unsupervised visual feature-discontinuity snapping (`snap = 1, 2` cells)** using stride-8 cosine dissimilarity $1 - \cos(f_t, f_{t-1})$.
4. **Isolated window margin scaling (`edge_scale` $\in \{0.40, 0.60, 0.75, 0.85, 1.00, 1.15\}$)** keeping exact P1-b smoothed peak scoring.

## 2. Quantitative Results

### 2.1 Controlled `dev38` Ablation (38 unseen dev videos; P1-b baseline = `scale=1.00, snap=0`)

| Variant | `dev38` `mAP@0.3` | `dev38` `mAP@0.5` | `dev38` `mAP@0.7` | `dev38` `Macro-AR` | Finding |
|---|---:|---:|---:|---:|---|
| **P1-b `Smoothed+SoftNMS` (`scale=1.00, snap=0`)** | **18.99%** | **6.81%** | **1.31%** | **27.41%** | **Reference default** |
| Multi-threshold (no `argmax` gate, 4,456 preds) | 8.54% | 3.17% | 0.58% | 30.08% | 2.5x background false positives crush precision |
| Argmax + Outer-Inner raw contrast re-scoring | — | 4.87% | — | — | Penalizes long multi-peak actions |
| Isolated `scale=0.40, snap=0` (tighter short boxes) | 12.35% | 4.81% | 1.35% | 21.05% | Under-segments long actions |
| Isolated `scale=0.75, snap=0` | 17.13% | 4.99% | 1.42% | 25.41% | Slight `@0.7` lift (+0.11 pp), hurts `@0.5` (-1.82 pp) |
| Isolated `scale=1.00, snap=1` (feature snap ±8f) | 18.24% | 6.36% | 0.89% | 26.82% | Feature snapping hurts `@0.5` (-0.45 pp) & `@0.7` (-0.42 pp) |
| Isolated `scale=1.00, snap=2` (feature snap ±16f) | 18.56% | 4.96% | 1.00% | 26.05% | Feature snapping hurts `@0.5` (-1.85 pp) |
| Isolated `scale=1.15, snap=0` (mild expansion) | 19.58% | 6.95% | 1.14% | 28.48% | Marginal `+0.14 pp` `@0.5`, drops `@0.7` (-0.17 pp) |

### 2.2 Frozen `cluster_test` Comparison (44 videos / 449 intervals)

| Method | `mAP@0.3` | `mAP@0.5` | `mAP@0.7` | `Macro-AR` | Class-Agnostic `Prop@0.3` |
|---|---:|---:|---:|---:|---:|
| Optical Flow Baseline (`P1-b`) | 0.37% | 0.02% | 0.02% | 1.06% | 1.01% |
| Raw Sliding `H1-MLP-Diff` (`P1-b`) | 12.87% | 4.19% | **0.52%** | **31.27%** | 31.26% |
| **Smoothed + Soft-NMS (`P1-b`, Retained Default)** | **15.43%** | **4.77%** | 0.25% | 23.85% | **41.97%** |
| Boundary Refiner v1 (no `argmax` gate) | 6.00% | 1.34% | 0.24% | 25.32% | 17.60% |
| Boundary Refiner v2 (`argmax` + raw contrast) | 10.87% | 3.65% | 0.34% | 23.51% | 30.53% |

## 3. Root-Cause Diagnosis & Production Decision

1. **Why unsupervised visual boundary snapping fails in X-ray fluoroscopy**: Frame-to-frame embedding discontinuities $1 - \cos(f_t, f_{t-1})$ fire strongly on C-arm table panning, X-ray radiation auto-exposure jumps, and contrast-dye injection flashes — events that do **not** align with catheter/guidewire action boundaries.
2. **Why shrinking fixed windows fails**: While some actions are short (~30 frames), many dominant actions span 200–800 frames; clip-classifier probability lag already under-segments long actions, so tightening windows lowers `mAP@0.5` (`6.81% -> 4.81%` on `dev38`).
3. **Production gate decision**: **Keep `P1-b Smoothed+SoftNMS` as the default proposal generator.** Achieving high-precision `mAP@0.5 / @0.7` requires an end-to-end **supervised 1D boundary-regression detector** (e.g., ActionFormer / BMN trained directly on dense full-video start/end targets), not post-hoc heuristics over clip probabilities.

Artifacts: `ix/vision/boundary_refiner.py`, `ix/eval/boundary_campaign.py`, `outputs/v4_p2b/boundary_results.json`.
