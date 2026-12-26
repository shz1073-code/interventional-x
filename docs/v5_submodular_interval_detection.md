# v5 Technical Report — Factorized Interval-Grid Detection & Quality-Anchored Submodular Coverage

## 1. Motivation & Forensic Diagnosis of ActionFormer-lite (`A0`)

Auditing our sealed 3-seed ActionFormer-lite detector (`ix/train/temporal_detector.py`, `A0`: dev `12.06% @0.5`, test `10.57% @0.5 / 1.72% @0.7`) on all 35,285 cached training cells and 38 development videos (402 GT intervals) uncovered three structural bottlenecks:

1. **-29.3 dB motion-stream SNR mismatch**: `build_video_sequence` concatenates a unit-norm residual stream `r_t` with an unnormalized temporal difference stream `d_t` (median norm `0.03483`), then adds isotropic Gaussian noise `randn * 0.02` (`RMS norm = 1.01193` per 2,560-dim stream — **29.06× larger than median motion signal**). Independent train-only RMS scaling with stream-relative noise (`alpha = 0.1`, `A2`) lifted dev `mAP@0.5` from `12.06% -> 12.56%` (removing noise entirely in `A1` dropped to `10.58%`).
2. **Duplicate crowding vs. candidate existence**: on `cluster_dev`, `264/402` GT intervals already had a qualifying correct-class prediction (`tIoU >= 0.5`), `0` predictions matched multiple same-class GTs, and `185` GTs had multiple duplicate qualifying predictions — yet only `44/402` reached Top-4 per video.
3. **Analytic 29-scale grid geometry**: constructing `d_j = round(2^{j/4}), j = 16..44` over stride-8 cells produces `994,539` training interval hypotheses covering **1,212/1,212 (100%)** training GTs at `tIoU >= 0.7` (median best tIoU `0.9408`).

## 2. Algorithmic Formulations

### 2.1 Factorized Prefix-Sum Interval-Grid Head (`ix/tad_intensity/interval_head.py`)
Given 4-block dilated temporal conv features `z_t ∈ R^128` (dilations `1, 2, 4, 8`), we factorize endpoint, interior-mean, and exterior-context projections **before** interval pooling:
$$f_h = W_l z_l + W_r z_r + (W_m + W_c)\bar z_h - W_c \bar z_{\text{ctx}} + w_d \log d + b,$$
reducing complexity from $O(|\mathcal{H}| D^2)$ to $O(T D^2 + |\mathcal{H}| D)$ (`96.5 -> 24.1 MiB` peak activation for the longest 49,289-interval video).

### 2.2 Exact Differentiable 1D Interval-Range Projection Operator (`ix/tad_intensity/projection.py`)
For half-open intervals `p = [s, e)` (`a = e - s`) and `h = [l, l + d)`, `tIoU(p, h) >= tau` is equivalent to `tau * a <= d <= a / tau` and one contiguous start range `s + m - d <= l <= e - m` (`m = ceil(tau * (a + d) / (1 + tau))`), plus two nested left-/right-clipped families. Sorting hypotheses by `(d, l)` computes exact full-grid threshold projection `K_tau @ lam` and its exact transpose `K_tau^T @ g` via `8.37` (`@0.5`) and `4.85` (`@0.7`) prefix-sum ranges per query — eliminating both query-sampling bias and the `9.05 GiB` dense incidence matrix (verified against `95,582` brute-force boundary checks and FP64 `gradcheck`, running at `0.953 s/epoch` at `2.11 GiB` peak VRAM on RTX 4090).

### 2.3 Controlled Falsification of Poisson Event-Intensity Learning (v1 -> v2)
Testing exact soft-assigned (`beta = 20`) Poisson count likelihood + projected MSE (`B3`, `B5`, `B8`) revealed a crisp scientific failure mode:
- **OOD upper-tail logit collapse**: `B5` recovered `92.7%` of aggregate training event mass (`1,123.8 / 1,212`), but only **`11.6%`** on unseen dev rigs (`46.6 / 402`), because the 99.99th-percentile logit dropped `-0.94 -> -3.78` (`e^{-2.84} ≈ 0.058`, ~17× attenuation; `z >= -3` share fell `66.0% -> 13.4%`). Hard Dirac assignment (`B8`) worsened dev mass recovery to `2.9%` (`7.59%` vs `11.88%`).
- **Peak-crowding truncation**: naive top-300 shortlisting (`C4`) discarded `243/402` GTs; exact full-grid marginal replay recovered `+132` GTs and lifted dev `mAP@0.5` `10.14% -> 12.76%` (`+2.62 pp`, paired 95% CI `[+1.25, +4.28]`).

### 2.4 Quality-Anchored Submodular Facility-Location Coverage (`ix/tad_intensity_v2/decoder.py`)
To decouple standalone quality (`q_p` from bounded `sigmoid` QFL `B1`) from duplicate suppression without any NMS hyperparameter (`sigma`) or OOD rate sensitivity, define normalized multi-threshold neighborhood support $\pi_{p,\tau,h} = \frac{\omega_\tau K_\tau(p,h)\lambda_h}{\sum_{\tau',h'}\omega_{\tau'} K_{\tau'}(p,h')\lambda_{h'}}$ and maximize:
$$F(S) = \sum_{\tau, h} \max_{p \in S} \left(q_p\,\pi_{p,\tau,h}\right), \qquad \Delta(p \mid S) = \sum_{\tau,h} \left[q_p\,\pi_{p,\tau,h} - M_{\tau,h}(S)\right]_+.$$
Properties proved and unit-tested (`1,000` randomized brute-force comparisons, 0 failures):
1. **Exact quality anchoring**: $F(\{p\}) = q_p$;
2. **Exact multiplicative scale invariance**: $\lambda' = c\lambda \implies F'(S) \equiv F(S)$;
3. **Monotone submodularity**: `(1 - 1/e)` cardinality-constrained greedy guarantee and exact CELF lazy greedy decoding (`~2.5 s` for all 9 arms on a 40,492-interval video).

## 3. Complete Locked Prospective Results (`cluster_test`, 44 Unseen Videos / 7 Unseen Rigs / 449 GT)

Development comparison locked **`V3`** (single-model Factorized QFL + **uniform geometric** facility-location coverage, zero learned intensity model, zero NMS tuning) as the strongest candidate (`dev mAP@0.5 = 15.84%`, `mAP@0.7 = 4.97%`, `V3 vs V1 mAP@0.7 = +0.79 pp [+0.08, +1.72]`, `7/7` rigs). One single locked prospective evaluation on `cluster_test` replicated every dev ordering:

| Arm | Model & Decoder | `mAP@0.3` | `mAP@0.5` | `mAP@0.7` | `Macro-AR` | `GT50 / 449` | `Top-4` | `wAP@0.5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A0` | Sealed ActionFormer-lite (3-seed) | 23.58% | 10.57% | 1.72% | 55.59% | 274 | 43 | 22.29% |
| `V0` (`C1`) | Factorized QFL + Top-300 Soft-NMS | 23.41% | 11.62% | 3.99% | 44.32% | 211 | 56 | 24.16% |
| `V1` | Factorized QFL + Full-Grid Soft-NMS | **25.36%** | 11.74% | 3.59% | 49.98% | 245 | 56 | 24.47% |
| **`V3` (Locked Winner)** | **Factorized QFL + Zero-Param Uniform Facility-Location** | 23.28% | **12.24%** | **4.06%** (**2.36×**) | **57.24%** | **288** | **57** | **26.05%** |
| `V3x` | Factorized QFL + Uniform Exclusion | 24.25% | 12.05% | 3.89% | **57.61%** | **288** | **57** | 25.79% |
| `V4` | Factorized QFL + B5 Intensity Facility-Location | 21.75% | 11.21% | 3.75% | 54.42% | 277 | 52 | 25.18% |
| `V4x` | Factorized QFL + B5 Intensity Exclusion | 23.98% | 11.83% | 3.68% | 57.22% | 289 | 53 | 25.45% |

**Paired 1,000x Video-Cluster Bootstrap 95% CIs on `cluster_test`:**
- **`V3 vs A0`**: `mAP@0.7` **`+2.34 pp [+0.24, +4.80]`** (statistically significant, `7/7` leave-one-rig-out positive, `3/3` seeds positive); `mAP@0.5` `+1.67 pp [-1.01, +5.12]` (`7/7` rigs, `3/3` seeds).
- **`V3 vs V1` (pure decoder ablation on identical frozen `B1` weights)**: `mAP@0.7` **`+0.47 pp [+0.08, +1.06]`** (statistically significant on both dev and test, `7/7` rigs, `3/3` seeds); `mAP@0.5` `+0.50 pp [-0.24, +1.28]` (`7/7` rigs, `3/3` seeds); `Macro-AR +7.26 pp` (`+43` GT50); `wAP@0.5 +1.58 pp`.
- **`V4 vs V3` (falsification control)**: `mAP@0.5` **`-1.03 pp [-1.74, -0.54]`** (`0/7` rigs), establishing that learned intensity under OOD shift hurts relative to uniform geometric coverage.

**Honest Boundaries**: `mAP@0.5` CIs cross zero against `A0`/`V1`, `V3` trades `-2.08 pp` `mAP@0.3` against `V1` for stricter boundary precision and recall, and `V3` was locked after the original `V4` dev gate failed (separately locked prospective comparison on the existing cohort).
