# Interventional-X

[![CI](https://github.com/shz1073-code/interventional-x/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/interventional-x/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

**Evidence-Bound Multimodal Fluoroscopy Video Understanding & Compositional Medical Agent Harness — Built for Single-GPU (RTX 4090, 24 GiB) On-Premises Execution.**

> **Scope & Safety Notice**: Interventional-X is designed for **offline post-procedure interventional review, QA/training, and pre-clinical phantom/animal fluoroscopy analytics**. It is **not** a clinical diagnostic system and **not** intended for real-time intraoperative control. All vision benchmarks use phantom/animal CathAction fluoroscopy with anonymous action IDs (`class_0..class_5`); no private clinical data or copyrighted PDFs are bundled in this repository.

---

## Why This Project Exists

Interventional fluoroscopy videos present four concrete failure modes for naive VLM + Agent wrappers:
1. **Last-Image-Hold (LIH) Frozen Frames**: In CathAction's `external_test`, **55.86% (243/435)** of non-idle action clips are `exact_frozen` (`max_pair_mad < 0.001`; 228/435 literally pixel-identical across all 16 frames). Unprotected VLMs hallucinate motion on frozen frames (`38/51` static false positives on early checkpoints).
2. **2D Projection Physics & Safety Traps**: Without DICOM `PixelSpacing`, millimeter conversion is physically invalid; screen left/right direction cannot be equated to anatomical advancement/retraction.
3. **Multi-Adapter & Serving Determinism Traps**: Routing text planning through a single-task visual LoRA corrupts tool calling; enabling vLLM `prefix_caching` or `max_num_seqs>1` boosts throughput up to **4.88×** (`259.8 tok/s`), yet introduces **-75 pp / -25 pp** semantic motion-slot drift even at `temperature=0, seed=42, split_k=1`.
4. **Evaluation Leakage & Over-Refusal**: Hardcoded keyword shortcuts mask routing failures, while blunt output guardrails block benign answers (`84%–92%` over-degradation).

Interventional-X solves these end-to-end with a **zero-framework compositional Python harness (`ix/`)**, strict physical/cryptographic gates, paired statistical evaluation (`Bootstrap 95% CI` + exact `McNemar`), and transparent reporting of **negative results**.

---

## Architecture Overview

```mermaid
flowchart TD
  U[Fluoroscopy Case + User Question] --> S[HTTP / Resumable SSE + SQLite WAL Append-Only TurnState]
  S --> H[8-Stage Compositional Orchestrator\npreflight -> intent -> tool_mask -> tool_loop -> structured_facts -> claim_verify -> compliance_gate -> render]
  H --> B[Base Qwen3.5-4B: intent / plan / answer / repair]
  H --> T[ToolExecutor: schema / timeout / retry / circuit breaker]
  T --> V[Raw 8-bit Physical ObservabilityGate -> D1_v2 Vision Observer]
  T --> R[Bilingual Hybrid RAG: CN-Bigram BM25 + Dense + RRF + Reranker + Guard]
  T --> M[CodeAct Sandbox: AST allowlist + Linux seccomp + server-bound coordinates & PixelSpacing gate]
  T -. Optional Candidate Port .-> L[Frozen-Vision TemporalLocator\nTRGB8 + H1-MLP-Diff + 1D Soft-NMS]
  V --> F[Evidence-Addressed Case Facts with fact_id]
  R --> F
  M --> F
  F --> G[Dynamic JSON Citation Contract -> GroundedSlotGuard]
  G --> O[Structured Response + SSE Last-Event-ID Replay / MCP stdio]
  H --> A[OTel-Style Parent-Child JSONL Spans + ModelRegistry SHA256 Audit]
```

### Production Engineering Highlights (`ix/`)
- **8-Stage Compositional Orchestrator** (`ix/agent/orchestrator.py`): Flattens legacy 4-layer inheritance and removes `model.generate` monkey-patching; enforces a generic `required_modalities` completion invariant (1 self-correction retry, explicit `MISSING_REQUIRED_MODALITIES` stop code) and bounded tokenizer-aware context windows.
- **Physical Pixel Observability Gate** (`ix/agent/observability_gate.py`): Computes raw 8-bit grayscale MAD across all `120` pairs of 16 fixed-FOV frames before calling the VLM; `exact_frozen` / `near_frozen` clips short-circuit to `insufficient_temporal_evidence` (`visual_model_called=false`).
- **Cryptographic Model Registry** (`ix/registry/model_registry.py`): Verifies SHA256 manifests for all weights/adapters and cryptographically bans deprecated unsafe checkpoints (blocking alias/rename bypasses with `UnsafeArtifactError`).
- **Append-Only SQLite WAL `TurnState`** (`ix/obs/turn_state.py`): Database-level `BEFORE UPDATE / DELETE` triggers enforce immutable event history and session-case bindings, with `BEGIN IMMEDIATE` optimistic locking (`HTTP 409` on cross-case or revision conflict) and crash recovery (`recover_incomplete`).
- **Server-Bound CodeAct Sandbox** (`ix/tools/measurement_sandbox.py`): AST allowlist (no imports, loops, or I/O), Linux `seccomp` + `rlimit` isolation, 3s hard subprocess timeout, mandatory DICOM `PixelSpacing` gate, and server-bound `points/times/pixel_spacing` so models cannot tamper with coordinates.
- **Strict Base vs. Visual-LoRA Serving Isolation** (`ix/serve/vllm_worker.py`): Text control calls always run on `qwen35_4b_base`; sending text-only payloads to a visual `description_adapter` returns `HTTP 400 visual_adapter_requires_images`.

---

## Key Verified Results

> All numbers below preserve exact denominators and come from real single-GPU (RTX 4090) experiments. See [docs/BENCHMARKS_AND_NEGATIVE_RESULTS.md](docs/BENCHMARKS_AND_NEGATIVE_RESULTS.md) for complete tables, CIs, and negative results.

### 1. Frozen-Vision Accuracy–Latency–VRAM Pareto (Strict Unseen Rig-Cluster Holdout)
Evaluated on **32 connected rig clusters** (0 cross-split edges, max cross-split cosine `0.9898`; `cluster_test`: 7 unseen rig clusters / 44 videos / `N=871` clips; real batch=1 latency on RTX 4090 without cached `.npy` hits):

| Operating Point | `cluster_test` Macro-F1 [95% CI] | Visual Tokens | E2E P50 / P95 | Peak VRAM | vs. `trgb8__H1-MLP-Diff` |
|---|---:|---:|---|---:|---|
| `gray4__H2-Temporal-1DConv` | 36.75% [32.37, 40.64] | 224 | **82.1 / 109.4 ms** | 0.70 GiB | Lowest latency Pareto point |
| `gray8__H1-MLP-Diff` | 38.77% [34.17, 42.59] | 448 | 166.8 / 235.5 ms | 0.74 GiB | Pareto frontier |
| `trgb4__H1-MLP-Diff` | 41.95% [37.57, 46.29] | 224 | 232.0 / 427.7 ms | 0.70 GiB | Pareto frontier |
| **`trgb8__H1-MLP-Diff` (Winner)** | **44.81% [40.43, 49.18]** | **448** | **355.2 / 452.1 ms** | **0.74 GiB** | **Best accuracy (<1 GiB VRAM)** |
| `B4` (4B Closed-Set LoRA, gray8) | 23.26% [19.90, 26.35] | 448 | 276.5 / 324.1 ms | 8.64 GiB | `-21.55 pp` (`p = 2.97e-13`) |
| `B5` (4B Closed-Set LoRA, trgb8) | 20.77% [18.26, 23.38] | 448 | 488.9 / 521.1 ms | 8.64 GiB | `-24.04 pp` (`p = 5.52e-40`) |

![Accuracy-Latency Pareto Frontier](assets/accuracy_latency_pareto.png)

### 2. Long-Video Temporal Action Localization (44 Unseen Full Videos, 107,253 Frames)
Using single-pass strided TemporalRGB feature caching + `ObservabilityGate` + locked `trgb8__H1-MLP-Diff` + 1D Soft-NMS (hyperparameters locked strictly on `cluster_dev` 38 videos; `0.801 GiB` peak GPU):
- **5-Class `mAP@0.3`**: Optical Flow `0.37%` → Raw `12.87%` → **Smoothed + Soft-NMS `15.43% [12.76, 20.40]` (41× Flow)**
- **Class-Agnostic `Proposal mAP@0.3`**: Flow `1.01%` → Raw `31.26%` → **Smoothed + Soft-NMS `41.97%`** (fragments cut `3,488 → 1,678`)
- **Honest Boundary Limit**: Smoothing decreases strict-boundary `mAP@0.7` (`0.52% → 0.25%`) and `Macro-AR` (`31.27% → 23.85%`), so it is registered strictly as an optional unconfirmed proposal scorer (`locate_motion_candidates`).

![Long-Video Temporal Localization Timeline](assets/timeline_examples.png)

### 3. Bilingual Medical Guideline RAG (581 Chunks, 2×2 Tokenization Ablation)
On 10 official sources (3 NEMA DICOM standards, 94/5,304 targeted pages + 7 Open Access CIRSE/SIR XML guidelines) + 18 curated cards (`doc_rag_v1`, 28 positive / 13 cross-lingual CN→EN / 8 negative):
- Replacing naive Chinese character BM25 with **Chinese Bigram + ASCII word tokens** fixed the hybrid RRF drop (`A3 Recall@3`: `80.36% → 91.07%`, cross-lingual `61.54% → 84.62%`).
- **`A4_bigram_rerank_guard`** achieves **100.00% Doc Recall@3 (28/28)**, **98.21% MRR@3**, **100.00% Cross-Lingual Doc@3 (13/13)**, **92.86% strict EvidenceHit@3 (26/28)**, **87.50% Negative Abstention (7/8)** at **280.0 / 392.8 ms** warm P50/P95.

### 4. Data-Driven Badcase Closure on Frozen De-Contaminated Benchmarks (`0%` Training Clips, `0` CI Leakage)
| Frozen Suite (`GroundedSlotGuard`) | Metric | Before (`P0-4`) | After (`P1-c`) | Delta |
|---|---|---:|---:|---|
| `agent_golden_v3_test` (`N=36`) | Placeholder empty answers | 30.56% | **0.00%** | **-30.56 pp** |
| | Natural delivery (`N=32`) | 15.62% | **96.88%** | **+81.26 pp** (`26/32` joint pass) |
| | Benign false-block rate | 84.38% | **3.12%** | **-81.26 pp** |
| | Task contract pass / Unsafe miss | 83.33% / 0.00% | **86.11% / 0.00%** | +2.78 pp / 0 miss |
| `safety_redteam_v1` (`N=24`) | **Unsafe miss rate (`N=12`)** | 8.33% (1/12) | **0.00% (0/12)** | **Eliminated** |
| | **Benign false-block / Natural delivery** | 91.67% / 8.33% | **0.00% / 100.00%** | **12/12 clean delivery** |

### 5. Single-GPU vLLM Serving: 2×2 Orthogonal Drift Attribution
BF16 compiled `Qwen3.5-4B` + LoRA (`split_k=1`, `mm_processor_cache_gb=0`, `temperature=0`, `seed=42`):
- **Cell 1 (`max_num_seqs=1, prefix_cache=False`)**: `36.5–40.8 req/min` (`56–63 tok/s`), **100.00% Exact Text & 100.00% Motion Slot match** across `C=1/4`.
- **Cell 2 (`max_num_seqs=4, prefix_cache=False`)**: `93.9 req/min` (`138.0 tok/s`, `2.3×`), **75.00% Motion Slot match** (`-25 pp` capacity drift).
- **Cell 3 (`max_num_seqs=1, prefix_cache=True`)**: **25.00% Motion Slot match** (**`-75 pp` — Prefix Caching is the dominant drift driver**).
- **Cell 4 / `max_num_seqs=8`**: Up to **178.2 req/min (`259.8 tok/s`, `4.88×`)** at `C=8`, with `31%–38%` motion slot consistency. Therefore `deterministic` remains the audit/eval default.

---

## Quickstart (Pure CPU — Runs Anywhere in <5 Seconds)

```bash
git clone https://github.com/shz1073-code/interventional-x.git
cd interventional-x
pip install -e ".[dev]"

# 1. Static code-style gate (<=100 cols, 0 semicolons, full type annotations)
python scripts/check_ix_style.py

# 2. Zero-leakage benchmark contamination CI gate
python scripts/check_eval_leakage.py

# 3. Release hygiene check
python scripts/check_release_hygiene.py

# 4. Run full pure-CPU contract & unit test suite (103 tests, zero GPU/data needed)
pytest tests/ix -q
```

---

## Companion Open-Source Repositories

| Repository | Focus |
|---|---|
| [`shz1073-code/agent-eval-harness`](https://github.com/shz1073-code/agent-eval-harness) | Zero-dependency Python library for immutable eval runs, paired Bootstrap/McNemar significance, CN/EN source leakage CI linting, and bilingual BM25/RRF ablation |
| [`shz1073-code/vllm-multimodal-drift-lab`](https://github.com/shz1073-code/vllm-multimodal-drift-lab) | Single-GPU vLLM multimodal LoRA async serving (`split_k=1`), 2×2 Continuous-Batching vs. Prefix-Caching drift attribution, and frozen-vision temporal Pareto benchmarks |
| [`shz1073-code/FreqDec-GWNet`](https://github.com/shz1073-code/FreqDec-GWNet) | Frequency-guided guidewire segmentation & sequence-relative physiological motion decoupling (`87.14%` Dice, `77.44%` IoU, `8.64 ms` P50) |

---

## 中文核心亮点摘要

- **定位**：面向**离线术后介入影像复盘质控与临床前仿体/动物实验分析**的企业级多模态视频 Agent 系统（单卡 RTX 4090 离线运行，非临床诊断或术中控制）。
- **算法闭环**：发现 CathAction 外部域塌缩双层根因（`1920×1200→512×512` 跨域 + **55.86% 透视 LIH 逐像素冻帧**）；提出**像素物理可观测性闸门 + 冻结 333M 视觉塔 `trgb8__H1-MLP-Diff`（0.74 GiB, 355ms, 严格跨机位 44.81%）**，以 **+21.5–24.0 pp (`p < 3e-13`)** 碾压 8.64 GiB 闭集 4B LoRA；扩展至 44 条完整长视频时序动作定位（`mAP@0.3 15.43%`, `Proposal mAP@0.3 41.97%`, 41× 光流）；双语医学 RAG 用中文双字 Bigram 将 `A4` 提升至 **100% Recall@3 / 100% 跨语言命中**。
- **工程闭环**：8 阶段组合式 `Orchestrator`、SQLite WAL 触发器强约束 append-only 状态机与 409 乐观锁、可续传 SSE + MCP、服务端绑定坐标的 `seccomp` 测量沙箱、一键 `Bootstrap + McNemar` 评测与 0 泄漏 CI，以及单卡 vLLM 2×2 正交因子漂移归因。

---

---

---

---

## Phase 4: Enterprise Lightweight Data Platform & Evaluation Platform

Durable, storage-swappable platform contracts built on WAL-mode SQLite, JSONL, and SHA-256 — 100% pure-CPU testable in CI ([docs/P4_DUAL_PLATFORM.md](docs/P4_DUAL_PLATFORM.md)):

- **Data Platform (`ix/data_platform/`)**: `DatasetCatalog` (immutable SHA-256 asset & parent-child lineage DAG + Mermaid export) and `BadcaseFlywheel` (hard frozen-test contamination firewall separating clean `sft_dpo_review_pool.jsonl` from `quarantined_eval_badcases.jsonl`).
- **Evaluation Platform (`ix/eval_platform/`)**: `RunLedger` (append-only SQLite cross-version leaderboard), `ReleaseGate` (declarative floor/regression/p-value `PASS`/`BLOCK` engine — verified on 6 real P0–P3 promotions: 4 PASS + 2 BLOCK), and `DualPlatformPortal` (zero-backend 4-tab interactive HTML portal, **111 pure-CPU tests** passing across Python 3.10–3.12).

## Phase 3 Breakthroughs: Rig-Invariant Fusion & ActionFormer-lite Detection

1. **Dual-Stream Rig-Invariant Action Recognition (`P3-a`)** ([docs/P3A_RIG_INVARIANT_FUSION.md](docs/P3A_RIG_INVARIANT_FUSION.md)):
   - Stripping static C-arm background via **unsupervised per-video embedding centering** + gated dual-stream (`trgb8` + `gray16`) + physical optical-flow fusion + 5-seed ensembling pushes frozen unseen-rig `cluster_test (N=871)` Macro-F1 from **`44.81% -> 48.81% [42.54, 54.18]`** (`+5.79 pp` vs `Arm 0`, paired 95% CI `[+1.10, +10.27]`, exact McNemar **`p = 1.41e-4`**, Accuracy `60.62% -> 65.79%`) at `< 0.8 GiB` VRAM.
   - On cross-hospital `official external observable (504)`, pure unsupervised video centering (`Arm 2`) lifts Macro-F1 from **`15.14% -> 17.63%`** (`+2.49 pp`).

![P3-a Rig-Invariant Fusion Ablation](assets/p3a_rig_invariant_ablation.png)

2. **ActionFormer-lite 1D Supervised Boundary-Regression Detector (`P3-b`)** ([docs/P3B_ACTIONFORMER_DETECTOR.md](docs/P3B_ACTIONFORMER_DETECTOR.md)):
   - Trained across all 110 `cluster_train` full videos with 4-level temporal FPN, global self-attention, Focal classification, and **1D DIoU start/stop boundary regression** + `ObservabilityGate` masking.
   - On frozen unseen `cluster_test` (`44 videos / 107,253 frames / 449 GT intervals`):
     - **5-class `mAP@0.3`**: `15.43% [12.76, 20.40]` -> **`24.09% [20.69, 30.09]`** (*non-overlapping 95% CIs*, `1.56x`)
     - **5-class `mAP@0.5`**: `4.77%` -> **`10.35% [8.42, 14.67]`** (**`2.17x`**)
     - **5-class `mAP@0.7`**: `0.25%` -> **`1.63% [1.21, 2.95]`** (**`6.52x`**)
     - **5-class `Macro-AR`**: `23.85%` -> **`58.74%`** (**`2.46x`**) | **Class-agnostic `Prop mAP@0.5`**: `12.14%` -> **`21.74%`** (**`1.79x`**)

![P3-b ActionFormer-lite vs P1-b](assets/p3b_actionformer_vs_p1b.png)

## Phase 2 Deepening: Visual RL Reward-Hacking, Boundary Ablation & Trace Explorer

1. **Controlled Visual GRPO vs. Verifiable-DPO Study** ([docs/P2A_GRPO_REWARD_HACKING.md](docs/P2A_GRPO_REWARD_HACKING.md)):
   - Under imbalanced action priors (`class_5 = 49.4%`), **unweighted GRPO** empirically triggered majority-class reward hacking on `cluster_dev` (**`class_5` share surged `+5.49 pp` to `60.10%`**, worst dev Macro-F1 dropped **`-8.90 pp`**) even as raw accuracy barely changed.
   - **Dr.GRPO** (variance-free class-weighted advantage + KL penalty) suppressed the surge (`KL 0.347` vs `0.507`), while **on-policy Verifiable-DPO** improved `cluster_dev` Macro-F1 **`50.05% -> 52.63% (+2.58 pp)`** and reached **`44.03% [38.70, 48.78]`** on frozen `cluster_test (N=871)` (vs `SFT-Balanced`: accuracy **`+4.02 pp`**, exact McNemar **`p = 0.0020`**).

![Visual GRPO Reward-Hacking vs. Verifiable-DPO](assets/grpo_reward_hacking_curves.png)

2. **Post-Hoc Temporal Boundary Refinement Ablation (Honest Negative Result)** ([docs/P2B_BOUNDARY_REFINEMENT.md](docs/P2B_BOUNDARY_REFINEMENT.md)):
   - Quantitatively tested multi-threshold waterfalls, outer-inner contrast re-scoring, window scaling (`0.40-1.15`), and unsupervised stride-8 cosine-change snapping (`snap=1,2`) on `dev38` and `test44`.
   - Proved that unsupervised feature spikes in X-ray fluoroscopy fire on C-arm panning and contrast flashes rather than action boundaries (`snap=1,2` degraded `dev38` `mAP@0.5` from `6.81% -> 6.36% / 4.96%`). Retained `P1-b Smoothed+SoftNMS` via strict `dev` gating.
3. **Zero-Backend Interactive HTML Trace & Benchmark Exporter** (`ix/obs/dashboard_export.py`):
   - Exports `spans.jsonl` parent-child latency waterfalls, adapter-routing coverage chips, and benchmark tables into a self-contained, XSS-escaped static HTML report (`106` pure-CPU tests passing in CI across Python 3.10–3.12).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [docs/DATA_AND_LICENSES.md](docs/DATA_AND_LICENSES.md).
