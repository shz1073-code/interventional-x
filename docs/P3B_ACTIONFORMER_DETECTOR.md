# P3-b: ActionFormer-lite 1D Multi-Scale Supervised Temporal Action Detector

> **Protocol**: Locked `cluster_rig_holdout` full videos (`110 cluster_train` encoded at stride-8 TRGB; `38 cluster_dev` for checkpoint/decoding selection; `44 unseen cluster_test` videos / `107,253` source frames / `449` ground-truth foreground intervals evaluated once with 1,000x video-level Bootstrap 95% CI). Strictly zero overlap with test videos and zero post-hoc test tuning.

## 1. Motivation & Architecture

In `P1-b` and `P2-b`, sliding a clip-level classifier (`H1-MLP-Diff`) over long videos topped out at `mAP@0.3 = 15.43%`, `mAP@0.5 = 4.77%`, and `mAP@0.7 = 0.25%` because fixed-window clip classifiers lack long-range sequence context and direct boundary supervision.

`ix/train/temporal_detector.py` implements an anchor-free **ActionFormer-lite 1D Multi-Scale Detector** directly on cached stride-8 frozen Qwen3.5 vision embeddings (`(T_v, 2560)`):

1. **Rig-Invariant Input Encoding (`D=5120`)**: Unsupervised per-video static-background centering $\text{L2Norm}(u_t - \bar{u}_v)$ concatenated with bidirectional temporal difference $\frac{1}{2}(u_{t+1} - u_{t-1})$.
2. **Long-Range Context + 4-Level Feature Pyramid**: Residual dilated 1D Conv stem + 2-layer Pre-LN Global Self-Attention Transformer + 4-level stride pyramid (`strides = 1, 2, 4, 8` cells = `8, 16, 32, 64` frames), matching short (`<96f`) through long (`>320f`) fluoroscopy actions.
3. **Anchor-Free Boundary Regression**: Shared FCOS-style heads trained with 5-class **Focal Loss** ($\alpha=0.25, \gamma=2.0$), **1D DIoU Boundary Distance Loss**, and **Centerness BCE** across 3 seeds (`42, 101, 202`), masked by the physical `ObservabilityGate` and decoded via dev-locked class-aware Soft-NMS (`score_threshold=0.10, nms_sigma=0.40`).

## 2. Frozen `cluster_test` Results (44 Unseen Videos / 449 GT Intervals)

| Method | 5-Class `mAP@0.3` (95% CI) | 5-Class `mAP@0.5` (95% CI) | 5-Class `mAP@0.7` (95% CI) | `Macro-AR` | `Prop mAP@0.3` | `Prop mAP@0.5` |
|---|---:|---:|---:|---:|---:|---:|
| Optical Flow (`P1-b`) | 0.37% `[0.10, 1.33]` | 0.02% `[0.00, 0.13]` | 0.02% `[0.00, 0.13]` | 1.06% | 1.01% | 0.02% |
| Raw Sliding `H1` (`P1-b`) | 12.87% | 4.19% | 0.52% | 31.27% | 31.26% | 9.49% |
| Smoothed + Soft-NMS (`P1-b`) | 15.43% `[12.76, 20.40]` | 4.77% | 0.25% | 23.85% | 41.97% | 12.14% |
| **ActionFormer-lite (`P3-b`, Ours)** | **`24.09% [20.69, 30.09]`** | **`10.35% [8.42, 14.67]`** | **`1.63% [1.21, 2.95]`** | **`58.74%`** | **`45.32%`** | **`21.74%`** |

### Per-Class `AP@0.5` on `cluster_test`
- `class_0`: `10.77%` | `class_1`: `9.27%` | `class_2`: `1.83%` | `class_3`: `11.26%` | `class_4`: `18.64%`

## 3. Key Findings & Honest Boundaries

1. **Non-Overlapping Confidence Interval Breakthrough**: `ActionFormer-lite` lifts `mAP@0.3` by **`+8.66 pp`** (`15.43% -> 24.09%`, non-overlapping 95% CIs `[12.76, 20.40]` vs `[20.69, 30.09]`), **more than doubles `mAP@0.5` (`4.77% -> 10.35%`, `2.17x`)**, jumps **`mAP@0.7` `6.52x`** (`0.25% -> 1.63%`), boosts `Macro-AR` **`2.46x`** (`23.85% -> 58.74%`), and lifts class-agnostic `Proposal mAP@0.5` **`1.79x`** (`12.14% -> 21.74%`).
2. **Honest Trade-Off**: The dev-locked threshold (`0.10`) emits more ranked proposals (`9,751` across 44 long videos, ~44/class/video after Soft-NMS) to maximize AP and recall; interactive agent display still renders only top-K proposals as unconfirmed candidates.

Artifacts: `ix/train/encode_train_videos.py`, `ix/train/temporal_detector.py`, `outputs/v4_p3b/detector_results.json`, `outputs/v4_p3b/p3b_actionformer_vs_p1b.png`.
