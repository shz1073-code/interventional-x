# Interventional-X

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CI](https://github.com/shz1073-code/interventional-x/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/interventional-x/actions)

**Multimodal X-ray fluoroscopy video understanding, grounded medical agent orchestration, and single-GPU vLLM LoRA serving on one RTX 4090 (24 GB).**

<p align="center">
  <img src="assets/system_architecture.png" alt="Interventional-X Architecture" width="100%">
</p>

## Why This Repo Exists

When we tried fine-tuning a 4B Vision-Language Model end-to-end on interventional fluoroscopy videos (catheter and guidewire motion), three real-world issues kept breaking our benchmarks:

1. **Frozen clips masquerading as motion**: auditing all 5,176 clips revealed that **55.86% (243/435)** of external foreground test clips are pixel-frozen (`MAD < 0.05`). Running a VLM on static frames forces hallucinations.
2. **Camera-rig domain shift**: end-to-end 4B LoRA fine-tuning memorized static C-arm backgrounds and scored only **23.26% Macro-F1** on unseen camera rigs (at 8.64 GiB VRAM).
3. **Silent serving drift and eval leakage**: enabling vLLM prefix caching on multimodal LoRA requests silently changed motion-slot predictions by **-75 pp** even at `temperature=0`, and loose regex rules easily leak test wording.

Interventional-X fixes each of those with small, testable building blocks — and runs **111 pure-CPU tests** in GitHub Actions without needing a GPU or proprietary weights.

---

## Try It in 30 Seconds (CPU Only)

```bash
git clone https://github.com/shz1073-code/interventional-x.git
cd interventional-x
pip install -e ".[dev]"

# Run the offline end-to-end walkthrough (gate -> detector decode -> release gate -> HTML portal)
python -m ix.cli demo --output /tmp/ix_demo

# Run all 111 unit tests and static/leakage checks
pytest tests/ix -q
python scripts/check_ix_style.py
python scripts/check_eval_leakage.py
```

---

## Main Results

### 1. Unseen Camera-Rig Action Recognition (`cluster_test`, 44 unseen videos / 871 clips)

Instead of fine-tuning the full 4B VLM, we freeze the Qwen3.5 vision encoder (`0.74 GiB` peak VRAM), strip static C-arm background per video without using any test labels, fuse motion-compensated RGB (`trgb8`), grayscale appearance (`gray16`), and physical optical flow, and average 5 seeds.

<p align="center">
  <img src="assets/p3a_rig_invariant_ablation.png" alt="Unseen Camera-Rig Ablation" width="96%">
</p>

| Method | Peak VRAM | Unseen-Rig Macro-F1 (95% CI) | Accuracy | Notes |
|---|---:|---:|---:|---|
| 4B End-to-End Closed-Set LoRA | 8.64 GiB | 23.26% | — | Overfits training rigs |
| Frozen Vision + Single-Stream MLP (`trgb8`) | 0.74 GiB | 44.81% `[40.43, 49.18]` | 60.62% | 355 ms E2E P50 |
| **Dual-Stream + Video Bg Centering + Flow (5-Seed)** | **0.74 GiB** | **48.81% `[42.54, 54.18]`** | **65.79%** | **+5.79 pp vs rich baseline (`p = 1.41e-4`)** |

On the harder cross-hospital external observable subset (`N = 504`), pure unsupervised per-video centering lifts Macro-F1 from **15.14% to 17.63%**, whereas adding raw uncentered appearance hurts (`12.00%`).

<details>
<summary><b>Accuracy vs. Latency Pareto across 34 single-GPU configurations</b></summary>
<br>
<img src="assets/accuracy_latency_pareto.png" alt="Accuracy Latency Pareto" width="96%">
</details>

---

### 2. Long-Video Temporal Action Detection (`44 unseen videos / 107,253 frames / 449 GT intervals`)

Sliding a clip classifier over multi-minute recordings misses boundaries and under-segments long actions. Training a 4-level **ActionFormer-lite 1D detector** (global self-attention + Focal classification + 1D DIoU start/stop regression) on video-centered dense embeddings more than doubles `mAP@0.5`:

<p align="center">
  <img src="assets/p3b_actionformer_vs_p1b.png" alt="ActionFormer-lite vs Sliding Window" width="96%">
</p>

| Detector | `mAP@0.3` | `mAP@0.5` | `mAP@0.7` | `Macro-AR` | `Top-4 Hits` | `Within-Video wAP@0.5` |
|---|---:|---:|---:|---:|---:|---:|
| Optical Flow Baseline | 0.37% | 0.02% | 0.02% | 1.06% | — | — |
| Smoothed Sliding-Window + Soft-NMS | 15.43% | 4.77% | 0.25% | 23.85% | — | — |
| ActionFormer-lite (Sealed `A0`, 3-Seed) | 23.58% | 10.57% | 1.72% | 55.59% | 43 / 449 | 22.29% |
| Factorized Interval-Grid QFL + Full-Grid Soft-NMS (`V1`) | **25.36%** | 11.74% | 3.59% | 49.98% | 56 / 449 | 24.47% |
| **Factorized QFL + Zero-Param Submodular Facility-Location (`V3`, Ours)** | 23.28% | **12.24%** | **4.06%** (**2.36×**) | **57.24%** | **57 / 449** | **26.05%** |

**v5 Algorithmic Deepening (`ix/vision/submodular_decoder.py`, [technical report](docs/v5_submodular_interval_detection.md))**:
- Auditing ActionFormer-lite revealed a `-29.3 dB` motion-stream augmentation mismatch and heavy duplicate crowding. Replacing stride-pyramid regression with a **factorized prefix-sum 29-scale interval-grid head** ($O(T D^2 + |\mathcal{H}| D)$) and a **zero-hyperparameter Quality-Anchored Submodular Facility-Location decoder** ($F(S)=\sum_{\tau,h}\max_{p\in S} q_p K_\tau(p,h)/|B_\tau(p)|$, exact `1 - 1/e` guarantee, exact multiplicative scale invariance, exact 1D interval-range prefix-sum operator):
  - Lifts strict **`mAP@0.7` `2.36×`** over ActionFormer-lite (**`+2.34 pp`, paired 95% CI `[+0.24, +4.80]`**, `7/7` leave-one-rig-out positive, `3/3` seeds positive) on locked unseen `cluster_test`;
  - On **identical frozen weights (`V3 vs V1`)**, outperforms Full-Grid Soft-NMS significantly on `mAP@0.7` across **both** dev (`+0.79 pp [+0.08, +1.72]`) and locked test (**`+0.47 pp [+0.08, +1.06]`**), while adding **`+7.26 pp` Macro-AR** (`+43` correct-class GT50) and **`+1.58 pp` within-video `wAP@0.5`**;
  - Cleanly falsified learned Poisson event-intensity weighting (`V4 vs V3 = -1.03 pp [-1.74, -0.54]`, `0/7` rigs) after diagnosing OOD upper-tail logit attenuation (`92.7%` train -> `11.6%` dev mass recovery).

<p align="center">
  <img src="assets/tad_v5_submodular_benchmark.png" alt="Locked cluster_test Submodular Facility-Location Temporal Detection Benchmark" width="96%">
</p>

**v6 Algorithmic Deepening — 3-Pillar Research Suite (`v6.0.0`, `cluster_test` kept strictly locked)**:
- **Pillar 1 — Exact Finite-Group LOO Covariance Decomposition & Autoregressive Sequence Oracles** ([report](docs/v6_p1_covariance_aware_pg_theory.md)): derived and verified (`max formula_error <= 4.9e-13` over up to `20,349` exact multinomial histograms) that shared-sample peer covariance drives `SN-RLOO`'s small-$G$ regression. An exploratory train-fitted `Gini-CovShrink-SN` estimator reduces exact full-H1 development gradient variance across all $G \in \{2,3,4,8,16\}$ (including **`-19.6%`** vs `SN-RLOO` at `G=16`, `4.463` vs `5.552`, 10k rig CI `[-1.303, -0.783]`). Exact autoregressive GRU / Causal Transformer / variable-length EOS oracles (`1,093` halted trajectories) quantify reward-weighted cross-token interactions and `Length-Norm-GRPO` directional rotation (`cos = 0.914–0.919`).
- **Pillar 2 — Rational 3-Threshold Interval Operators & Decoupled Ordered-Survival TAD** (`ix/vision/rational_interval_ops.py`, [report](docs/v6_p2_structured_temporal_detection.md)): generalized exact 1D interval-range projection to arbitrary rational thresholds (`0.3, 0.5, 0.7`) and transversal-matroid bipartite matching. Selected strictly via 3-fold grouped training-rig CV (`18` train rigs), `P2-2` lifted `cluster_dev` (38 unseen videos / 7 unseen rigs) 3-seed ensemble `mAP@0.3` **`26.13% -> 32.14%`** (`+6.02 pp`, 10k rig CI `[+1.50, +12.49]`), `mAP@0.5` **`15.82% -> 19.54%`** (`+3.72 pp`, rig CI `[-0.21, +6.51]`), `mAP@0.7` **`4.95% -> 7.60%`** (`+2.65 pp`), and `Macro-AR` `58.19% -> 61.95%` (single-seed SD cut `1.55 -> 0.12 pp`), while transparently failing 2 of 7 mandatory acceptance criteria (`GT50 262 < 280`, `Top-4 69 < 70`) with Class 2/4 and short-event regressions — keeping `cluster_test` 100% locked.
- **Pillar 3 — Verifier Gradient Alignment, `DR-GradInfluence` & Qwen3.5-4B 32-Layer Probe** ([report](docs/v6_p3_verifier_gradient_and_qwen_probe.md)): showed on real `Qwen3.5-4B` verifier trajectories that `Full-BCE` (`8/60`) and `Full-BT-Margin` (`18/60`) share identical 90% pairwise ranking yet diverge sharply in expected gradient cosine (`+0.816` vs `+0.567`) and 5-seed selector true utility (`49.88%` vs `43.75%`), with honest `Physical-Only-BCE` control (`49.96%`), `-10.7%` to `-19.4%` conditional audit MSE cuts via `DR-GradInfluence`, and 32-layer `Qwen3.5-4B` BF16 drift measurements.

<p align="center">
  <img src="assets/v6_p2_tad_structured_dev.png" alt="Pillar 2 Decoupled Ordered-Survival and 3-Threshold Submodular TAD on cluster_dev" width="96%">
</p>
<p align="center">
  <img src="assets/v6_p1_covshrink_and_seq_oracle.png" alt="Pillar 1 Covariance-Aware LOO Shrinkage and Autoregressive Sequence Oracles" width="96%">
</p>

**v7 Algorithmic Deepening (`v7.0.0`, `cluster_test` kept strictly locked)**:
- **V7-1 — Exact Multilabel Conditional Bayes Survival, 16-Cell Factorial & Power-Weighted Submodular TAD** (`ix/vision/power_submodular_decoder.py`, [report](docs/v7_tad_multilabel_survival.md)):
  - Diagnosed v6 `P2-2`'s redundant `event * identity` multiplier and measured `2.464%` (`24,505 / 994,539`) multi-class proposal overlap at `tIoU >= 0.3`. Removing that redundant factor at inference alone recovered `+3.07 pp` Macro-AR and `+4.21 pp` GT50 on identical weights.
  - Across a balanced 16-cell 2×2×2×2 factorial on 3-fold 18-rig CV, exact multilabel conditional Bayes survival improved `8/8` matched pairs on `mAP@0.3` (`+2.32 pp`), `mAP@0.5` (`+1.57 pp`), `mAP@0.7` (`+0.99 pp`), `Macro-AR` (`+2.69 pp`), and `GT50` (`+2.89 pp`). Strict 9/9-floor screening returned `winner = null`; a post-screening exploratory `cluster_dev` evaluation of unconstrained CV Rank #1 (`A11/deep/power_0.5`, 3 seeds) passed **6/7 mandatory dev gates** (`mAP@0.3 34.38%` [+8.26 pp vs `P2-0`, rig CI `[+4.67, +12.08]`], `mAP@0.5 17.76%` [+1.89 pp], `mAP@0.7 5.24%`, `Macro-AR 67.33%` [+9.13 pp], `GT50 305/402` [+40], `LORO 7/7`, `Short Top-4 7/125`, `-70%` duplicates vs `P2-2`), missing `Hits@4 >= 70` by 1 event (`69/70`).
- **V7-2 — Exact 2.98M-Parameter `Qwen3.5-4B` LoRA Score Gram, Online RLVR & Strict Unique-Budget Streaming `DR-GradInfluence`** ([report](docs/v7_lora_rlvr_and_unique_dr.md)):
  - Verified exact `0.000000` 32-clip cached-vs-live parity under deterministic backward and computed exact 6×6 LoRA score Gram matrices (`|pi^T G pi| <= 8.02e-13`, 192 train / 192 dev clips). Prospective `Gini-CovShrink-SN` cuts real 2.98M-param LoRA MSE by **`-52.1%` (`G=2`) to `-20.3%` (`G=16`)** vs `SN-Logit` and **`-52.1%` to `-16.0%`** vs `RLOO` (strictly negative rig & video CIs at all `G`), matching live 64-clip online probe cosines (`Global 0.808`, `Gini 0.719` vs `RLOO 0.695`, `SN-RLOO 0.588`), while honestly disclosing failed LoRA semantic admission vs `Frozen-Vision+H1` (`26.62%` vs `46.69%`) and single-seed online F1 variance.
  - Under a strict `478/2,394` (`19.97%`) unique-label streaming budget across 10 seeds (expected-correctness gradient simulation), `DR-GradInfluence` cuts exact finite-block correction MSE **`-60.47%`** vs `DR-Uniform` (`CI [56.62%, 63.82%]`) and **`-57.06%`** vs `DR-Uncertainty`, capturing `84.7%` of `Oracle-PPS-floor`.
- **V7-3 — `Qwen3.5-4B` Single-Factor Causal Drift Dissection** ([report](docs/v7_qwen_hybrid_drift_causal.md)):
  - Falsified Gated-DeltaNet chunk-vs-recurrent state drift on Transformers 5.19.0 (`1.17e-6..1.91e-6` state rel-L2; `P6` sequential recurrence costs `9.15×` latency for minimal gain), exposed BF16 vision-encoder batching (`V2_vision_only`: `10.44%` final drift, `66.7%` Top-1, `N=24`) as >2× larger than every LM factor (`4.84%–5.13%`), showed `full_attention` injects `1.5×–1.9×` more local error per layer than `linear_attention`, and quantified FP32 vision (`-391×` embedding drift, `100%` internal batch Top-1 consistency, `0.0221` KL shift vs BF16 ref) plus full-FP32 causal closure (`0.0005%–0.0034%`, `100%` Top-1, `N=6`).

<p align="center">
  <img src="assets/v7_tad_factorial_and_dev.png" alt="V7-1 TAD 16-Cell Factorial and Exploratory cluster_dev Evaluation" width="96%">
</p>
<p align="center">
  <img src="assets/v7_lora_rlvr_and_unique_dr.png" alt="V7-2 Exact 2.98M-Param Qwen3.5-4B LoRA Gram Variance and Streaming DR-GradInfluence" width="96%">
</p>
<p align="center">
  <img src="assets/v7_qwen_hybrid_drift_causal.png" alt="V7-3 Qwen3.5-4B Single-Factor Causal Drift Dissection and FP32 Closure" width="96%">
</p>

---

### 3. Exact-Oracle Gated Policy-Gradient Study & `SN-RLOO` ([technical report](docs/v5_gated_pg_oracle_sn_rloo.md))

Eliminating all experimental confounds across 5 seeds (`eval`-mode dropout, matched KL `0.05`) and measuring every estimator directly against the **exact analytical full-parameter policy gradient oracle** $\nabla_\theta J = \sum_a \pi_\theta(a|x) r(a) \nabla_\theta \log\pi_\theta(a|x)$:

- **`GRPO-StdNorm` gradient distortion**: cosine similarity falls to **`0.575`** (~55° bias, relative bias `2.97×`), minority-class gradient share collapses **`78.6% -> 44.5%` (`-34.1 pp`)**, and MSE reaches `4.96` (`103.6×` higher than `SN-RLOO`).
- **Closed-form Score-Norm Optimal LOO (`SN-RLOO`, also packaged in [video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit))**: weighting LOO rewards by $\|e_{a_j}-\pi\|_2^2 = 1 - 2\pi_{a_j} + \|\pi\|_2^2$ stays **strictly unbiased** with zero extra backward passes, captures **`99.9%`** of full-network optimal baseline geometry, cuts gradient variance **`-33.9%` at `G=16`** (`-41.1%` at `p=0.6, G=8`), and achieves the highest 5-seed locked test Macro-F1 (**`43.92% ± 0.87%`**, `+1.51 pp` vs SFT, **`-58%` seed SD** vs RLOO).

<p align="center">
  <img src="assets/gated_pg_oracle_sn_rloo.png" alt="Exact Oracle Gradient Variance and 5-Seed SN-RLOO Policy Optimization" width="96%">
</p>

<details>
<summary><b>Earlier visual GRPO reward-hacking &amp; Verifiable-DPO curves</b></summary>
<br>
<img src="assets/grpo_reward_hacking_curves.png" alt="GRPO Reward Hacking Study" width="96%">
</details>

---

### 4. Video Verifier Bypass & Mixed-Gate GRPO Signal Study

To audit video quality verifiers and post-training reward signals without touching frozen evaluation suites, we built an isolated 3-tier verification bypass (now also packaged standalone as **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)**). Evaluating `Qwen3.5-4B` across 12 unseen sources (72 stress trajectories):

- **Zero-cost Expected-Logit de-saturation** removes discrete greedy tie saturation (**52/72 -> 0/72**) and lifts pure-VLM pairwise win rate **8.3% -> 35.0%** (`46.7%` adaptive).
- **L0 CPU physical short-circuiting** cuts L2 GPU calls by **52.8%** (`597.8 -> 330.3 ms/video`); strict `mine -> eval` calibration reaches **90.0%** pairwise win, **83.3%** group top-1 (`p = 0.00195`), **83.3%** clean retention, and **1.7%** degraded leak (`ReleaseGate PASS`).
- **Mixed hard-gate GRPO finding**: although `Pointwise-BCE` and `BT-Margin-HN` match on ranking (`90.0%`) and admission leak (`1.7%`), hard-rejected `0.0` clips pull the GRPO group mean down so `BT-Margin-HN` leaks **18/60** positive advantages to degraded clips vs. **8/60 (-55%)** for `Pointwise-BCE`.

<p align="center">
  <img src="assets/video_verifier_v2_benchmark.png" alt="Video Verifier 5-Arm Ablation and Mixed-Gate GRPO Geometry" width="96%">
</p>

---

### 5. Grounded Agent, Bilingual RAG & Single-GPU vLLM Serving

- **Bilingual CN/EN Medical RAG** (`581` chunks from 10 official standards): switching BM25 from CJK characters to bigrams + dense RRF + reranking + threshold guard raised Doc Recall@3 from **80.36% to 100.0% (28/28)**, MRR@3 to **98.21%**, cross-lingual Recall@3 to **100.0% (13/13)**, and negative abstention to **87.50% (7/8)** at `280 ms` warm P50.
- **Evidence-Bound Safety & Tool Sandbox**: every answer claim must bind to a live `fact_id`; DICOM calibration queries without `PixelSpacing` are refused in an AST + seccomp + 3s sandbox. On held-out agent (`N=36`) and red-team (`N=24`) suites (0% training video overlap, 0 leakage lint hits): empty placeholder answers dropped **30.56% / 54.17% -> 0.00%**, unsafe red-team misses dropped **8.33% -> 0.00%**, and benign false blocks dropped **84.38% -> 3.12%** (gold) / **91.67% -> 0.00%** (red-team).
- **vLLM 2x2 Serving Drift Audit**: even with `temperature=0`, `seed=42`, and custom RTX 4090 `split_k=1` Triton LoRA configs, `enable_prefix_caching=True` causes **-75 pp** motion-slot drift vs. **-25 pp** for `max_num_seqs=4` batching (peak throughput `178.2 req/min` / `4.88x`).
- **Lightweight Data & Eval Platform** (`ix/data_platform/`, `ix/eval_platform/`): WAL SQLite asset & lineage catalog, contamination-safe badcase flywheel (quarantining frozen test items from SFT/DPO pools), append-only `RunLedger`, declarative `ReleaseGate` (`PASS`/`BLOCK`), and an offline 4-tab HTML portal.

---

## Repository Layout

```text
ix/
├── agent/          # 8-stage orchestrator, physical pixel gate, grounding & safety guards
├── backends/       # HF & vLLM client adapters (lazy GPU imports)
├── data_platform/  # SQLite asset & lineage DAG catalog + contamination-safe badcase flywheel
├── eval/           # Statistical eval CLI, leakage lint, serving drift attribution
├── eval_platform/  # Append-only SQLite RunLedger, declarative ReleaseGate, static HTML portal
├── serve/          # AsyncLLM vLLM worker (split_k=1 audit), HTTP/SSE server with replay
├── tools/          # Bilingual RAG adapter, CodeAct measurement sandbox, MCP bridge
├── train/          # Rig-invariant fusion, ActionFormer-lite 1D detector, GRPO/DPO study
└── vision/         # Sliding-window & boundary-refiner decoders, temporal metrics
configs/            # RTX 4090 split_k=1 Triton JSON, synthetic CI eval suites
docs/               # Deep-dive technical notes, benchmarks, and negative results
tests/ix/           # 111 pure-CPU contract and unit tests
```

## Related Repositories

If you only need one standalone piece without the medical video stack:

- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency Python library & CLI (`aeh`) for immutable eval runs, paired Bootstrap/McNemar tests, CN/EN leakage CI lint, SHA-256 verified `RunLedger`/`ReleaseGate`, 4-layer `BadcaseFlywheel`, and SQLite WAL `LeaseQueue`.
- **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Single-GPU AI serving infra: hybrid KV-cache/linear-state capacity planner, async OpenAI SSE TTFT/TPOT/Goodput benchmarker, RTX 4090 `split_k=1` configs + GPU audit RPC, and 2x2 drift attribution.
- **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** — CPU-first 3-tier video verifier funnel, expected-logit VLM de-saturation, AB/BA position-bias swap audit, and GRPO/DPO reward diagnostics.
- **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** — Real-time frequency-guided fluoroscopy guidewire segmentation & motion decoupling (`87.14%` Dice, `8.64 ms` P50).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
