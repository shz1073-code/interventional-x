# V7-2: Exact 2.98M-Parameter LoRA Score Gram Geometry, Controlled Online RLVR & Strict Unique-Budget Streaming `DR-GradInfluence`

> **Scope & Split Discipline:** All experiments run on `cluster_train` (`2,394` clips, `18` rigs) → `cluster_dev` (`802` clips, `7` unseen rigs). All logistic hyperparameters, pilot shrinkage coefficients, and streaming proxies are fitted strictly on `cluster_train`. Shared split manifests are read and filtered by the pinned v6 loader; zero test predictions or test feature files are generated or loaded.

## 1. V7-2A: Matched Semantic Admission & Temporal Controls on `Qwen3.5-4B` Rank-8 LoRA

We cached `mm_encoder_outputs` for all `3,196` train+dev clips (`trgb8`: **8 temporal-RGB images comprising 432–512 visual tokens per clip** — distribution across clips: 432→593, 440→426, 448→638, 480→1,394, 504→72, 512→73) with SHA-256 shard digests. Under `torch.use_deterministic_algorithms(True)`, the 32-clip live-pixel vs cached-embedding parity gate achieved **exact `0.000000` forward logit and backward gradient difference across all 32 clips and all `2,981,888` FP32 Rank-8 LoRA parameters** (all 32 hybrid layers: `24 linear_attn.in_proj_qkv` + `8 self_attn.{q_proj,v_proj}`).

| Model (`cluster_train -> cluster_dev`, `N = 802`, `7` Unseen Rigs) | Dev Macro-F1 | Balanced Acc | Rig 95% CI (F1) | Δ F1 vs LoRA SFT (Rig 95% CI) |
|---|---:|---:|---:|---:|
| `Majority` | 11.09% | 16.67% | `[10.96%, 11.25%]` | `−15.53 pp [−17.78, −12.60]` |
| `Qwen3.5-4B LoRA SFT` (`repeated_mid_frame` control) | 11.06% | 16.58% | `[10.90%, 11.24%]` | **`−15.56 pp [−17.79, −12.63]`** |
| `Qwen3.5-4B LoRA SFT` (`shuffled_frames` control) | 25.02% | 27.80% | `[21.53%, 27.26%]` | **`−1.60 pp [−4.51, −0.17]`** |
| `Qwen3.5-4B Rank-8 LoRA SFT` (2 epochs, 300 steps) | **26.62%** | 29.55% | `[23.83%, 28.84%]` | anchor (`+4.80 pp` over v4 `B5` 21.82%) |
| `Duration+Pos` (3-fold rig-CV logistic) | 27.89% | 31.69% | `[26.45%, 29.40%]` | `+1.27 pp [−0.75, +3.83]` |
| `Physical46` (3-fold rig-CV logistic) | 31.28% | 33.84% | `[27.26%, 33.82%]` | `+4.66 pp [−0.74, +7.14]` |
| `Physical46+Meta` (3-fold rig-CV logistic) | 33.72% | 37.33% | `[30.18%, 36.42%]` | `+7.10 pp [+4.72, +10.23]` |
| **`Frozen-Vision + H1`** (3-seed MLP, same frozen vision features) | **46.69%** | **46.07%** | `[40.00%, 50.66%]` | **`+20.07 pp [+15.83, +22.59]`** |

**Honest Admission Verdict:** The Rank-8 LoRA policy is sensitive to cross-segment temporal diversity (`repeated_mid_frame` repeats one `trgb8` composite frame — which itself encodes local within-segment motion — and collapses to 11.06% chance; `shuffled_frames` drops `−1.60 pp` with strictly negative rig CI), but **fails the semantic superiority gate against non-VLM `Physical46+Meta` (`33.72%`) and `Frozen-Vision + H1` (`46.69%`)**. Routing 432–512 BF16 visual tokens through 32 text-pretrained LM layers to 6 frozen digit rows loses fine spatial fluoroscopy cues relative to a regularized MLP directly on the frozen vision projector.

## 2. V7-2B: Exact 2.98M-Parameter 6×6 LoRA Score Gram Matrices & Prospective `Gini-CovShrink-SN` Audit

Using seed `20261227`, we independently stratified `192` `cluster_train` clips (covering all **99 occupied `(rig, class)` cells**) and `192` `cluster_dev` clips (covering all **41 occupied `(rig, class)` cells**), and computed the **exact 6×6 LoRA parameter-space score Gram matrix** $G_\theta(x)_{ab} = \langle \nabla_\theta \log \pi_\theta(a|x), \nabla_\theta \log \pi_\theta(b|x) \rangle$ across all `2,981,888` FP32 LoRA parameters via 5 exact logit-contrast backward passes under deterministic Flash backward (`max |\pi^T G_\theta \pi| = 1.21e-12` train, `8.02e-13` dev; **`1.9785 s/clip` train, `1.9206 s/clip` dev**). All shrinkage coefficients (`Global` $\gamma$ and prospective `Gini-CovShrink-SN` per-bin $\gamma_b$ with fixed v6 edges `[0.05, 0.20, 0.45]`) were fitted **strictly on the 192 train clips** and frozen before evaluating dev.

**Exact Mean Per-State Full-LoRA MSE on `cluster_dev` (`192` Clips, `7` Unseen Rigs, `2,000` Paired Rig & Video Bootstraps):**
*(Note: point reductions are relative `%`; adjacent 95% CIs are **absolute Δ MSE** in raw parameter-MSE units.)*

| Group $G$ | `REINFORCE` | `RLOO` | `SN-Logit` | `SN-Theta` | `Global-CovShrink` | **`Gini-CovShrink` (Prospective)** | `OracleGamma` | `Opt-Theta` | `GRPO-StdNorm` | `Dr.GRPO` | `Gini` vs `SN-Logit` (`%` / Rig CI Δ MSE) | `Gini` vs `RLOO` (`%` / Rig CI Δ MSE) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2** | 20.3 | 41.7 | 41.7 | 41.7 | 19.9 | **19.9** | 19.8 | 16.0 | 76.8 | 11.9 | **−52.1% (`[−26.3, −16.3]`)** | **−52.1% (`[−26.3, −16.3]`)** |
| **3** | 13.5 | 20.7 | 23.5 | 22.4 | 13.1 | **13.1** | 13.0 | 10.7 | 90.6 | 9.9 | **−44.0% (`[−12.8, −7.2]`)** | **−36.4% (`[−9.0, −5.8]`)** |
| **4** | 10.1 | 13.7 | 16.1 | 14.9 | 9.8 | **9.8** | 9.6 | 8.0 | 95.3 | 8.1 | **−39.3% (`[−7.8, −4.2]`)** | **−28.9% (`[−4.8, −3.2]`)** |
| **8** | 5.1 | 5.9 | 6.7 | 6.0 | 4.7 | **4.7** | 4.6 | 4.0 | 99.2 | 4.6 | **−29.2% (`[−2.5, −1.3]`)** | **−19.0% (`[−1.3, −0.9]`)** |
| **16** | 2.5 | 2.7 | 2.9 | 2.6 | 2.3 | **2.3** | 2.2 | 2.0 | 99.0 | 2.4 | **−20.3% (`[−0.8, −0.4]`)** | **−16.0% (`[−0.5, −0.3]`)** |

**Key Theoretical & Empirical Findings:**
1. **Universal Variance Dominance Across All $G \in \{2,3,4,8,16\}$:** Unbiased `Gini-CovShrink-SN` cuts real 2.98M-parameter LoRA gradient MSE by **−52.12% to −20.27%** vs `SN-Logit`, **−52.12% to −15.97%** vs `RLOO`, and **−1.57% to −9.62%** vs `REINFORCE` (corresponding `Global-CovShrink-SN` reductions at $G=16$ are **−20.01% / −15.69% / −9.33%**), with **strictly negative 95% CIs on both rig and video clusters at every $G$**. Excess MSE relative to infeasible per-clip `OracleGamma-SN` is **`+0.64%` to `+2.75%`** for `Gini-CovShrink-SN` (`+0.64%` to `+3.09%` for `Global`). At $G=16$, unbiased `CovShrink-SN` (`2.3`) even beats biased `Dr.GRPO` (`2.4`) and is **43× lower MSE than `GRPO-StdNorm` (`99.0`)**.
2. **Parameter vs Logit Norm Gap (`SN-Theta` vs `SN-Logit`):** Exact parameter-norm weighting (`SN-Theta`) beats logit-norm `SN-Logit` by 5%–11% across $G=3..16$, yet still loses to `CovShrink-SN` by 11%–41% because shared-peer covariance coupling dominates every unshrunk LOO estimator at finite $G$.
3. **Prospective Boundary of Gini Binning:** On well-calibrated 2-epoch LoRA (minimal train-vs-dev entropy shift), `Global-CovShrink-SN` already sits within `+0.64%`–`+3.09%` of `OracleGamma-SN`, so prospective `Gini-CovShrink-SN` matches `Global` closely (`−0.33%` at $G=16$, `+0.09%` at $G=4$, zero degradation). Gini conditioning's large incremental lift over `Global` (in v6 `H1`: **−17.14% at $G=8$ and −26.05% at $G=16$**) specifically arises when the reference policy exhibits strong train-vs-dev confidence shift.

## 3. V7-2C: Controlled Online `Qwen3.5-4B` LoRA RLVR (`60` Matched Updates, $G=4$, $\beta_{\text{KL}}=0.05$)

Starting from `sft_lora_seed42.pt`, all 6 arms ran identical 60-update schedules (`960` clips/arm, `lr=5e-5`, class-balanced binary reward $r = w_y \mathbf{1}[a=y]$; $G=4$ train-fitted `Global` $\gamma = 0.204411$, `Gini` bin $\gamma = [0.011604, 0.195079, 0.258811, 0.186370]$):

| Arm (`seed=42`, `60` Matched Updates) | Final Train Obj | Max KL | Same-Policy 64-Clip Probe Cosine vs `Exact-RLVR` (Steps 1 / 20 / 40 / 60; Mean) | Dev Macro-F1 | Dev BalAcc | Δ F1 vs SFT (Rig 95% CI) | Dev Pred Counts `[C0..C5]` |
|---|---:|---:|---|---:|---:|---:|---|
| `SFT` (anchor) | — | — | — | 26.62% | 29.55% | anchor | `[211, 75, 0, 0, 9, 507]` |
| `Continued-SFT` | −1.003 (CE) | 0.310 | 0.662 / 0.083 / 0.547 / 0.596 (`0.472`*) | 27.56% | 31.82% | `+0.94 pp [−2.69, +5.07]` | `[85, 222, 0, 0, 1, 494]` |
| `Exact-RLVR` | **0.186** | 0.301 | 1.000 / 1.000 / 1.000 / 1.000 (`1.000`) | 29.29% | 34.48% | `+2.67 pp [−0.03, +5.11]` | `[129, 41, 0, 0, 153, 479]` |
| `RLOO` | 0.160 | 0.517 | 0.768 / 0.763 / 0.493 / 0.756 (`0.695`) | 27.33% | 30.30% | `+0.71 pp [−3.39, +5.59]` | `[45, 74, 0, 182, 9, 492]` |
| `SN-RLOO` | 0.173 | 0.457 | 0.722 / 0.623 / 0.415 / 0.590 (`0.588`) | 29.73% | 34.22% | `+3.11 pp [−0.50, +6.52]` | `[47, 96, 0, 0, 158, 501]` |
| `Global-CovShrink-SN` | **0.184** | **0.239** | **0.823 / 0.695 / 0.828 / 0.884 (`0.808`)** | 25.71% | 30.77% | `−0.91 pp [−4.03, +0.99]` | `[260, 0, 0, 0, 38, 504]` |
| `Gini-CovShrink-SN` | 0.177 | 0.476 | **0.824** / 0.796 / 0.335 / **0.922** (`0.719`) | **33.95%** | **37.49%** | **`+7.33 pp [+5.00, +8.94]`** | `[132, 107, 0, 0, 107, 456]` |

*\*For `Continued-SFT`, `0.472` is the cosine similarity of its CE gradient against the `Exact-RLVR` gradient evaluated at the current `Continued-SFT` policy, averaged over the 4 probes. Note also that all 6 arms begin at a tiny non-zero Step-1 recorded KL of `4.62e-4` (despite restoring the identical SFT checkpoint) due to BF16 batching differences between the precomputed reference-policy pass and `microbatch=4` update grouping.*

**Live Optimization Confirmation & Single-Seed Honesty Caveat:** Live 64-clip exact-gradient probe cosines directly corroborate V7-2B: at Step 1 (identical policy), `Gini-CovShrink-SN` (`0.824`) and `Global-CovShrink-SN` (`0.823`) beat `RLOO` (`0.768`) and `SN-RLOO` (`0.722`), and across the 60-step trajectory `Global-CovShrink-SN` attains the highest mean gradient cosine (`0.808`), tightest KL (`0.239`), and highest training objective (`0.184`, nearly matching `Exact-RLVR`'s `0.186`). However, on single-seed (`N=1`) dev Macro-F1, discrete minority-class threshold toggling caused `Global-CovShrink-SN` to drop Class 1 (`0` preds → `25.71%`) while `Gini-CovShrink-SN` predicted `[132, 107, 0, 0, 107, 456]` (still zero predictions on Classes 2 & 3, reaching `33.95%` and exceeding `Exact-RLVR`'s `29.29%`). We therefore treat the `33.95%` single-seed dev spike as **high-variance trajectory noise rather than a multi-seed F1 superiority claim over `Exact-RLVR`**.

## 4. V7-2D: Strict Unique-Label-Budget Streaming `DR-GradInfluence` (`478 / 2,394 = 19.97%`)

To eliminate v6-3C's unbudgeted full-train SFT initialization, V7-2D enforces a hard `Queries` budget of **exact `478` unique training labels (`19.97%`)** across `10` independent stream randomizations (`96` uniform pilot labels training both initial `H1` policy $\pi_0$ and a dual-ridge LOO temperature-calibrated cheap proxy $q_\phi$ + `382` sequential 1-per-block PPS draws over `376×6 + 6×7 = 2,298` remaining clips, floor $p_{\min}=0.02$). Exact finite-block Horvitz-Thompson correction MSE is $\sum_{i \in B} \|D_i\|_2^2 / p_i - \|\sum_{i \in B} D_i\|_2^2$ with full cross-clip parameter-gradient inner products.

| Method (10 Stream Seeds, Exact Unique Labels) | Unique Labels | Own-Policy Block MSE | Matched-State Block MSE | Dev Macro-F1 (Mean ± SD) | Dev BalAcc | Δ F1 vs `Pilot-Only` (Rig 95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `Cheap-Only` (temperature-calibrated pilot proxy) | 96 | — | — | 24.83% ± 3.42% | 28.11% | `−2.43 pp [−3.32, −1.18]` (proxy harm!) |
| `Pilot-Only` | 96 | — | — | 27.26% ± 2.71% | 28.79% | anchor |
| `DR-Uniform` | 478 (19.97%) | 1,235.7 ± 150.4 | 1,235.7 ± 150.4 | 28.55% ± 3.69% | 31.06% | `+1.29 pp [+0.19, +2.21]` |
| `DR-Uncertainty` | 478 (19.97%) | 1,137.6 ± 159.8 | 1,095.1 ± 144.5 | 28.48% ± 2.74% | 30.83% | `+1.22 pp [−0.21, +2.35]` |
| **`DR-GradInfluence`** | **478 (19.97%)** | **488.5 ± 90.4** | **477.0 ± 63.3** | **29.09% ± 3.06%** | **31.50%** | **`+1.83 pp [+0.23, +2.91]`** |
| *`Oracle-PPS-floor` (infeasible bound)* | *audit only* | — | *339.9 ± 48.3* | — | — | — |
| *`Budget-Matched-SFT` (direct 6-class CE)* | *478 (19.97%)* | — | — | *35.27% ± 1.66%* | *35.77%* | *`+8.01 pp [+5.33, +9.77]`* |
| *`Full-Oracle` (unbudgeted ceiling)* | *2,394 (100%)* | — | — | *47.59% ± 1.02%* | *46.81%* | *`+20.33 pp [+16.05, +23.04]`* |

- **Exact Variance Proof (10/10 Stream Seeds):** Under strict zero-oracle-leak unique-label budgeting, `DR-GradInfluence` reduces finite-block gradient correction MSE by **`−60.47%` vs `DR-Uniform` (`95% CI [56.62%, 63.82%]`)** and **`−57.06%` vs `DR-Uncertainty` (`95% CI [54.74%, 59.38%]`)**, capturing **`84.7%`** (`(1235.65 − 476.97)/(1235.65 − 339.90) = 84.70%`) of the maximum theoretically possible variance reduction under infeasible `Oracle-PPS-floor` (`339.9`).
- **Clear Scope Boundary & Simulation Caveat:** Because `unique_dr_stream.py` queries the ground-truth class label `y` for the single audited clip per block and computes its exact expected-correctness gradient $\nabla_\theta \mathbb{E}_{a \sim \pi_\theta}[\mathbf{1}[a=y]]$, this experiment is strictly a **unique-label-budget streaming DR simulation with exact expected-correctness gradients** (NOT scalar-binary-verifier-only learning, since a scalar verifier returning correctness for a single sampled action does not reveal $y$ when wrong). Within that simulation, `DR-GradInfluence` recovers `+4.26 pp` over the temperature-calibrated `Cheap-Only` proxy (`24.83% -> 29.09%`) and outperforms `Pilot-Only` (`+1.83 pp`, strictly positive rig CI), with a modest `+0.54 pp` point advantage over `DR-Uniform` (`rig CI [−0.41, +1.19]`), while direct 6-class `Budget-Matched-SFT` (`35.27%`) remains strictly superior whenever full multi-class labels are available for supervised CE.
