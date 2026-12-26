# Changelog

## v6.0.0 (2026-12-26)
- **Pillar 1 — Exact Finite-Group LOO Variance Decomposition, Covariance-Aware Shrinkage & Autoregressive Sequence Oracles (`docs/v6_p1_covariance_aware_pg_theory.md`, `assets/v6_p1_covshrink_and_seq_oracle.png`)**:
  - Derived and verified (`max formula_error <= 4.9e-13` over up to 20,349 exact histograms) that shared-sample peer covariance drives `SN-RLOO`'s small-$G$ regression. Exploratory train-fitted `Gini-CovShrink-SN` reduces exact full-H1 dev variance across all $G \in \{2,3,4,8,16\}$ (`-19.6%` vs `SN-RLOO` at $G=16$, `4.463` vs `5.552`, 10k rig CI `[-1.303, -0.783]`).
  - Added exact autoregressive neural sequence oracles (GRU, Causal Transformer, variable-length EOS Transformer), quantifying reward-weighted cross-token interactions and `Length-Norm-GRPO` directional rotation (`cos = 0.914–0.919`).
- **Pillar 2 — Exact Rational 3-Threshold Interval Operators & Decoupled Ordered-Survival TAD (`ix/vision/rational_interval_ops.py`, `docs/v6_p2_structured_temporal_detection.md`, `assets/v6_p2_tad_structured_dev.png`)**:
  - Generalized exact 1D interval-range projection to arbitrary rational thresholds (`0.3, 0.5, 0.7`), multi-threshold submodular decoding, and exact bipartite maximum-matching / transversal-matroid rank (`tests/ix/test_rational_interval_ops.py`).
  - Training-rig-CV-selected `P2-2` lifted `cluster_dev` ensemble `mAP@0.3` `26.13% -> 32.14%` (`+6.02 pp`, rig CI `[+1.50, +12.49]`), `mAP@0.5` `15.82% -> 19.54%` (`+3.72 pp`), `mAP@0.7` `4.95% -> 7.60%` (`+2.65 pp`), and `Macro-AR` `58.19% -> 61.95%`; two mandatory conjunction gates remained unmet (`GT50 262 < 280`, `Top-4 69 < 70`) and `cluster_test` remains strictly locked.
- **Pillar 3 — Verifier Gradient Alignment, `DR-GradInfluence` & Qwen3.5-4B 32-Layer Reference Probe (`docs/v6_p3_verifier_gradient_and_qwen_probe.md`, `assets/v6_p3_verifier_grad_and_qwen32l.png`)**:
  - Demonstrated on real `Qwen3.5-4B` verifier trajectories that `Full-BCE` (`8/60`) and `Full-BT-Margin` (`18/60`) match on 90% pairwise ranking yet diverge sharply in initial gradient cosine (`+0.816` vs `+0.567`) and coupled selector true utility (`49.88%` vs `43.75%`), with full physical-only control (`49.96%`) and repeated-occurrence budget disclosures.

## v5.0.0 (2026-12-26)
- **Zero-Hyperparameter Quality-Anchored Submodular Facility-Location Temporal Detection (`ix/vision/submodular_decoder.py`, `docs/v5_submodular_interval_detection.md`)**:
  - Exact 1D interval-range prefix-sum threshold projection (`build_interval_index`, `project_intensity`) and CELF lazy greedy submodular decoder (`submodular_facility_location_decode`, exact quality anchoring, exact multiplicative scale invariance, `1 - 1/e` guarantee).
  - Locked prospective `cluster_test` (44 unseen videos / 449 GT): `V3` lifts strict **`mAP@0.7` `2.36×` (`1.72% -> 4.06%`, `+2.34 pp [+0.24, +4.80]`)** over sealed ActionFormer-lite (`A0`) and beats matched Full-Grid Soft-NMS (`V1`) on identical frozen weights (`mAP@0.7 +0.47 pp [+0.08, +1.06]` test / `+0.79 pp [+0.08, +1.72]` dev, `Macro-AR +7.26 pp`, `+43` GT50, `wAP@0.5 +1.58 pp`).
- **Exact-Oracle Gated Policy-Gradient Study & `SN-RLOO` (`docs/v5_gated_pg_oracle_sn_rloo.md`)**:
  - Confound-free 5-seed exact full-parameter oracle gradient audit proving `GRPO-StdNorm` 0.575 cosine / `-34.1 pp` minority gradient collapse, bit-for-bit algebraic collapse of naive LOO gate decomposition to RLOO, and closed-form strictly unbiased **`SN-RLOO`** (`-33.9%` variance at `G=16`, `-41.1%` at `p=0.6`, highest 5-seed test Macro-F1 `43.92% ± 0.87%` with `-58%` seed SD).
- Added publication charts (`assets/tad_v5_submodular_benchmark.png`, `assets/gated_pg_oracle_sn_rloo.png`) and unit tests (`tests/ix/test_submodular_decoder.py`).

## v4.5.0 (2026-12-23)
- Documented the isolated **Video Verifier Bypass & Mixed-Gate GRPO Signal Study** (`assets/video_verifier_v2_benchmark.png`): zero-cost Expected-Logit de-saturation (`52/72 -> 0/72` saturated ties, pure-VLM rank `8.3% -> 35.0%`), 52.8% L2 GPU call reduction, strict `mine -> eval` `90.0%` win / `83.3%` clean / `1.7%` leak (`ReleaseGate PASS`), and `Pointwise-BCE` (`8/60`) vs. `BT-Margin-HN` (`18/60`) GRPO positive-advantage geometry.
- Extracted the standalone AI Infra verifier package as `shz1073-code/video-verifier-kit` (`v0.1.0`) and cross-linked updated `agent-eval-harness` (`v0.4.0`) and `vllm-multimodal-drift-lab` (`v0.5.0`).

## v4.4.0 (2026-12-09)
- **Phase 4 Lightweight Data Platform (`ix/data_platform/`)**:
  - `DatasetCatalog` (WAL-mode SQLite SHA-256 asset & lineage DAG registry with conflict protection,
    frozen benchmark locks, ancestor/descendant traversal, and Mermaid DAG export).
  - `BadcaseFlywheel` (failure ingestion + deduplication + hard frozen-test contamination firewall
    routing contaminated rows strictly to `quarantined_eval_badcases.jsonl`).
- **Phase 4 Evaluation Platform (`ix/eval_platform/`)**:
  - `RunLedger` (append-only SQLite cross-version experiment leaderboard & baseline ledger).
  - `ReleaseGate` (declarative floor/ceiling/regression/p-value policy engine emitting `PASS`/`BLOCK`
    decisions; verified on 6 real P0–P3 audits: 4 PASS + 2 BLOCK).
  - `DualPlatformPortal` (zero-backend 4-tab XSS-escaped interactive HTML portal unifying Catalog,
    Leaderboard, Release Gates, and Badcase Flywheel).

## v4.3.0 (2026-12-09)
- **P3-a Dual-Stream Rig-Invariant Video Action Recognition** (`ix/train/rig_invariant_fusion.py`):
  Unsupervised per-video static-background centering + dual-stream (`trgb8` + `gray16`) + physical
  optical-flow gated fusion + 5-seed ensemble lifts unseen-rig `cluster_test (N=871)` Macro-F1 from
  **44.81% -> 48.81% `[42.54, 54.18]`** (`+5.79 pp` vs rich baseline, paired 95% CI `[+1.10, +10.27]`,
  exact McNemar `p = 1.41e-4`), and boosts cross-hospital `external observable (504)` from
  **15.14% -> 17.63%** via pure video centering (`Arm 2`).
- **P3-b ActionFormer-lite 1D Multi-Scale Supervised Temporal Action Detector** (`ix/train/temporal_detector.py`):
  Trained on all 110 `cluster_train` full videos with Focal + 1D DIoU boundary regression + Centerness
  over rig-invariant video-centered sequences; lifts frozen `cluster_test (44 videos / 449 GT)`
  5-class `mAP@0.3` from **15.43% -> 24.09% `[20.69, 30.09]`** (non-overlapping 95% CIs!),
  **`mAP@0.5` 2.17x (`4.77% -> 10.35%`)**, **`mAP@0.7` 6.52x (`0.25% -> 1.63%`)**,
  `Macro-AR` **2.46x (`23.85% -> 58.74%`)**, and class-agnostic `Prop mAP@0.5` **1.79x (`12.14% -> 21.74%`)**.

## v4.2.0 (2026-12-09)
- **P2-a Visual RL & Reward-Hacking Study** (`ix/train/action_rl_study.py`, `ix/eval/rl_study_plot.py`):
  Controlled comparison of `SFT-Standard`, `SFT-Balanced+tau`, `GRPO-Unweighted` (empirical
  `class_5` collapse +5.49 pp / worst dev F1 -8.90 pp), `Dr.GRPO-InvFreq-KL`, and on-policy
  `Verifiable-DPO` (dev +2.58 pp to 52.63%; frozen `cluster_test` 44.03%, McNemar `p=0.0020` vs `SFT-Balanced`).
- **P2-b Boundary-Aware Temporal Refinement Ablation** (`ix/vision/boundary_refiner.py`):
  Multi-scale waterfall + outer-inner contrast + unsupervised feature-change snapping ablation,
  quantitatively diagnosing why fluoroscopy C-arm/contrast spikes break unsupervised snapping and
  retaining `P1-b Smoothed+SoftNMS` via strict `dev38` gating.
- **P2-c Zero-Backend Interactive HTML Trace & Benchmark Exporter** (`ix/obs/dashboard_export.py`):
  Single-file XSS-escaped latency waterfall, adapter-routing coverage, and benchmark dashboard.
- **Reliability Fix** (`ix/serve/app.py`): Fixed SSE stream terminal-event race condition under
  fast concurrent completion (`latest[-1].revision <= after`) verified across Python 3.10/3.11/3.12 CI.

## v4.1.0 (2026-12-08)
- Initial public open-source release of Interventional-X (`ix/` compositional 8-stage orchestrator,
  physical `ObservabilityGate`, 34-point RTX 4090 Pareto benchmark, bilingual CJK RAG, 2x2 vLLM
  serving drift attribution, zero-leakage CI gates, and 103 pure-CPU contract tests).
