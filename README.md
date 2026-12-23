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

| Detector | `mAP@0.3` (95% CI) | `mAP@0.5` (95% CI) | `mAP@0.7` (95% CI) | `Macro-AR` | Proposal `mAP@0.5` |
|---|---:|---:|---:|---:|---:|
| Optical Flow Baseline | 0.37% | 0.02% | 0.02% | 1.06% | 0.02% |
| Raw Sliding-Window MLP | 12.87% | 4.19% | 0.52% | 31.27% | 9.49% |
| Smoothed + Soft-NMS | 15.43% `[12.76, 20.40]` | 4.77% | 0.25% | 23.85% | 12.14% |
| **ActionFormer-lite (3-Seed, Ours)** | **24.09% `[20.69, 30.09]`** | **10.35% `[8.42, 14.67]`** | **1.63% `[1.21, 2.95]`** | **58.74%** | **21.74%** |

---

### 3. Visual GRPO Reward-Hacking vs. Verifiable DPO

With `class_5` making up 49.4% of training clips, standard unweighted GRPO triggers majority-class collapse within 5 epochs (`class_5` share jumps `+5.49 pp` to `60.10%`, worst dev F1 drops `-8.90 pp`). Switching to variance-free Dr.GRPO weighting fixes standard-deviation cancellation, while on-policy **Verifiable DPO** lifts dev Macro-F1 `+2.58 pp` (`50.05% -> 52.63%`) and improves test accuracy `+4.02 pp` over balanced SFT (`p = 0.0020`).

<p align="center">
  <img src="assets/grpo_reward_hacking_curves.png" alt="GRPO Reward Hacking Study" width="96%">
</p>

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
