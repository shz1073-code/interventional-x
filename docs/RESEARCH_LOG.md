# Interventional-X Research Chronology (v4–v7)

This archive preserves the full v4–v7 experimental chronology, negative results, and figures from Interventional-X's single-RTX-4090 fluoroscopy research campaign. See the individual deep-dive reports under `docs/` for full protocols and tables.

## v4: Physical Observability, Rig-Invariant Fusion, ActionFormer-lite & Dual Platform

- **Unseen Camera-Rig Action Recognition (`cluster_test`, 44 unseen videos / 871 clips, [report](P3A_RIG_INVARIANT_FUSION.md))**: freezing the Qwen3.5 vision encoder (`0.74 GiB` VRAM), applying unsupervised per-video static-background centering, and fusing dual-stream (`trgb8` + `gray16`) + optical flow over 5 seeds lifted Macro-F1 from **44.81% -> 48.81% `[42.54, 54.18]`** (`+5.79 pp` vs. rich baseline, exact McNemar `p = 1.41e-4`), vs. `23.26%` at `8.64 GiB` for 4B end-to-end LoRA. On cross-hospital `external observable (504)`, pure centering lifted Macro-F1 `15.14% -> 17.63%`.
- **Long-Video Temporal Action Detection (`44` videos / `107,253` frames / `449` GT intervals, [report](P3B_ACTIONFORMER_DETECTOR.md))**: ActionFormer-lite 1D multi-scale detector over video-centered embeddings lifted `mAP@0.3` `15.43% -> 24.09%`, `mAP@0.5` `4.77% -> 10.35% (2.17x)`, and `mAP@0.7` `0.25% -> 1.63% (6.52x)`.
- **GRPO Reward-Hacking & Boundary-Refinement Ablations ([P2-a](P2A_GRPO_REWARD_HACKING.md), [P2-b](P2B_BOUNDARY_REFINEMENT.md))**: diagnosed `class_5` majority collapse (`+5.49 pp`, worst dev F1 `-8.90 pp`) under unweighted GRPO vs. on-policy `Verifiable-DPO` (`44.03%`, McNemar `p = 0.0020`), and showed why contrast-spike feature snapping degrades fluoroscopy boundaries.
- **Video Verifier Bypass (`v4.5.0`, extracted to `video-verifier-kit`)**: zero-cost Expected-Logit de-saturation eliminated `52/72 -> 0/72` greedy ties, L0 physical short-circuiting cut L2 GPU calls by `52.8%`, and `Pointwise-BCE` cut degraded GRPO positive-advantage leaks `18/60 -> 8/60 (-55%)` vs. `BT-Margin-HN` at identical `90.0%` pairwise win / `1.7%` admission leak.

<p align="center">
  <img src="../assets/p3a_rig_invariant_ablation.png" alt="Unseen Camera-Rig Ablation" width="95%">
</p>
<p align="center">
  <img src="../assets/p3b_actionformer_vs_p1b.png" alt="ActionFormer-lite vs Sliding Window" width="95%">
</p>
<p align="center">
  <img src="../assets/accuracy_latency_pareto.png" alt="Accuracy Latency Pareto" width="95%">
</p>
<p align="center">
  <img src="../assets/grpo_reward_hacking_curves.png" alt="GRPO Reward Hacking Study" width="95%">
</p>
<p align="center">
  <img src="../assets/video_verifier_v2_benchmark.png" alt="Video Verifier 5-Arm Ablation" width="95%">
</p>

## v5: Zero-Hyperparameter Submodular Interval Detection & Exact-Oracle `SN-RLOO`

- **Submodular Facility-Location Temporal Detection ([report](v5_submodular_interval_detection.md))**: replacing stride-pyramid regression with a factorized prefix-sum 29-scale interval-grid head and zero-hyperparameter Quality-Anchored Submodular Facility-Location decoding (`ix/vision/submodular_decoder.py`) lifted locked `cluster_test` `mAP@0.7` **`2.36x` (`1.72% -> 4.06%`, `+2.34 pp [+0.24, +4.80]`)** over sealed ActionFormer-lite (`A0`) and outperformed matched Full-Grid Soft-NMS (`V1`) on identical frozen weights (`mAP@0.7 +0.47 pp [+0.08, +1.06]` test / `+0.79 pp [+0.08, +1.72]` dev, `Macro-AR +7.26 pp`, `wAP@0.5 +1.58 pp`), while falsifying learned Poisson intensity (`V4 vs V3 = -1.03 pp`).
- **Exact-Oracle Gated Policy-Gradient Study ([report](v5_gated_pg_oracle_sn_rloo.md))**: proved `GRPO-StdNorm` distorts imbalanced gated gradients (`0.575` cosine, `-34.1 pp` minority gradient share, `103.6x` MSE vs. `SN-RLOO`), proved naive LOO gate decomposition collapses algebraically to RLOO, and introduced closed-form strictly unbiased `SN-RLOO` (`-33.9%` variance at `G=16`, `43.92% +/- 0.87%` 5-seed locked test Macro-F1, `-58%` seed SD vs. RLOO).

<p align="center">
  <img src="../assets/tad_v5_submodular_benchmark.png" alt="Locked cluster_test Submodular TAD Benchmark" width="95%">
</p>
<p align="center">
  <img src="../assets/gated_pg_oracle_sn_rloo.png" alt="Exact Oracle Gradient Variance and 5-Seed SN-RLOO" width="95%">
</p>

## v6: 3-Pillar Algorithmic Deepening (`cluster_test` Locked)

- **Pillar 1 — Finite-Group LOO Covariance & Autoregressive Sequence Oracles ([report](v6_p1_covariance_aware_pg_theory.md))**: derived and verified (`max error <= 4.9e-13`) that shared-sample peer covariance causes `SN-RLOO`'s small-`G` regression; exploratory train-fitted `Gini-CovShrink-SN` cut exact dev variance across all `G in {2,3,4,8,16}` (`-19.6%` vs. `SN-RLOO` at `G=16`). Exact autoregressive GRU/Transformer/EOS oracles (`1,093` trajectories) quantified `Length-Norm-GRPO` directional rotation (`cos = 0.914–0.919`).
- **Pillar 2 — Rational 3-Threshold Interval Operators & Decoupled Ordered-Survival TAD ([report](v6_p2_structured_temporal_detection.md))**: generalized exact 1D prefix-sum projection (`ix/vision/rational_interval_ops.py`) to arbitrary rational thresholds and transversal-matroid matching; `P2-2` lifted `cluster_dev` `mAP@0.3` `26.13% -> 32.14%`, `mAP@0.5` `15.82% -> 19.54%`, `mAP@0.7` `4.95% -> 7.60%`, while transparently missing 2 of 7 mandatory dev criteria (`GT50 262 < 280`, `Top-4 69 < 70`) so `cluster_test` remained locked.
- **Pillar 3 — Verifier Gradient Alignment, `DR-GradInfluence` & Qwen3.5-4B 32-Layer Probe ([report](v6_p3_verifier_gradient_and_qwen_probe.md))**: showed `Full-BCE` (`+0.816` cosine, `49.88%` utility) vs. `Full-BT-Margin` (`+0.567`, `43.75%`) diverge despite identical 90% ranking, with `Physical-Only-BCE` control (`49.96%`), `-10.7%..-19.4%` audit MSE via `DR-GradInfluence`, and 32-layer BF16 SDPA drift profiles.

<p align="center">
  <img src="../assets/v6_p2_tad_structured_dev.png" alt="Pillar 2 Ordered-Survival 3-Threshold TAD" width="95%">
</p>
<p align="center">
  <img src="../assets/v6_p1_covshrink_and_seq_oracle.png" alt="Pillar 1 Covariance-Aware Shrinkage and Sequence Oracles" width="95%">
</p>
<p align="center">
  <img src="../assets/v6_p3_verifier_grad_and_qwen32l.png" alt="Pillar 3 Verifier Gradient Alignment and Qwen 32-Layer Probe" width="95%">
</p>

## v7: Multilabel Survival TAD, Real 2.98M LoRA Gram & Causal Drift Dissection (`cluster_test` Locked)

- **V7-1 — Multilabel Conditional Bayes Survival & Power-Weighted Submodular TAD ([report](v7_tad_multilabel_survival.md))**: diagnosed v6's redundant `event * identity` multiplier and measured `2.464%` multi-class proposal overlap. Across a 16-cell 3-fold 18-rig CV factorial, multilabel conditional Bayes survival improved `8/8` matched pairs (`+2.32 pp mAP@0.3`, `+1.57 pp mAP@0.5`, `+0.99 pp mAP@0.7`, `+2.69 pp Macro-AR`, `+2.89 pp GT50`). Strict 9/9-floor screening returned `winner = null`; exploratory `cluster_dev` of `A11/deep/power_0.5` passed 6/7 dev gates (`mAP@0.3 34.38%`, `Macro-AR 67.33%`, `GT50 305/402`, `-70%` duplicates), missing `Hits@4 >= 70` by 1 event (`69/70`).
- **V7-2 — Exact 2.98M-Parameter `Qwen3.5-4B` LoRA Score Gram & Unique-Budget Streaming DR ([report](v7_lora_rlvr_and_unique_dr.md))**: prospective `Gini-CovShrink-SN` cut real 2.98M-param LoRA MSE `-52.1% (G=2)` to `-20.3% (G=16)` vs. `SN-Logit` and `-52.1%` to `-16.0%` vs. `RLOO` with strictly negative rig/video CIs; under a strict `478/2,394 (19.97%)` unique-label budget across 10 stream seeds, `DR-GradInfluence` cut finite-block correction MSE `-60.47%` vs. `DR-Uniform` and `-57.06%` vs. `DR-Uncertainty`.
- **V7-3 — `Qwen3.5-4B` Single-Factor Causal Drift Dissection ([report](v7_qwen_hybrid_drift_causal.md))**: falsified Gated-DeltaNet chunk-vs-recurrent state drift (`1.17e-6..1.91e-6`), identified BF16 vision-encoder batching (`V2_vision_only`: `10.44%`, `66.7%` Top-1, `N=24`) as >2x larger than every LM factor (`4.84%–5.13%`), and proved full-FP32 causal closure (`0.0005%–0.0034%`, `100%` Top-1, `N=6`).

<p align="center">
  <img src="../assets/v7_tad_factorial_and_dev.png" alt="V7-1 TAD 16-Cell Factorial" width="95%">
</p>
<p align="center">
  <img src="../assets/v7_lora_rlvr_and_unique_dr.png" alt="V7-2 Exact LoRA Gram and Streaming DR" width="95%">
</p>
<p align="center">
  <img src="../assets/v7_qwen_hybrid_drift_causal.png" alt="V7-3 Qwen3.5-4B Causal Drift Dissection" width="95%">
</p>
