# Interventional-X

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CI](https://github.com/shz1073-code/interventional-x/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/interventional-x/actions)

**Flagship multimodal X-ray fluoroscopy video understanding and grounded medical agent case study — proving our three standalone AI-infra libraries under single-RTX-4090 stress.**

<p align="center">
  <img src="assets/system_architecture.png" alt="Interventional-X Architecture" width="100%">
</p>

## Why This Case Study Exists

Fine-tuning a 4B Vision-Language Model end-to-end on real interventional fluoroscopy recordings exposed three harsh production failure modes that drove our entire architecture:

1. **Pixel-frozen clips forcing hallucinations**: auditing all 5,176 clips showed **55.86% (243/435)** of external foreground test clips are pixel-frozen (`MAD < 0.05`). A physical `ObservabilityGate` must run before any VLM call.
2. **Camera-rig domain shift**: end-to-end 4B LoRA memorized static C-arm backgrounds and collapsed to **23.26% Macro-F1** on unseen camera rigs (`8.64 GiB` VRAM).
3. **Silent serving drift, reward distortion, and eval leakage**: enabling vLLM prefix caching shifted multimodal LoRA motion-slot outputs by **-75 pp** at `temperature=0`, std-normalized GRPO rotated imbalanced gradients by ~55°, and naive eval scripts leaked test wording.

Each reusable infrastructure layer discovered under this stress test has been extracted into a focused companion library:

- **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Causal serving-drift dissection, confidence-bounded stability routing, HF-config KV planner, and async SSE benchmarker.
- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency Python stdlib anytime-valid sequential release gates, noisy-judge power planning, multi-turn fault replay, SHA-256 verified ledgers, contamination firewalls, and SQLite WAL `LeaseQueue`.
- **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** — Pure-NumPy `Inclusion-PG` & `SN-RLOO` variance reduction, arbitrary-`(K, M)` expected-logit calibration, unique-budget streaming DR auditing, and optional `[video]` 3-tier funnel.

---

## Try It in 30 Seconds (Pure CPU, No GPU Required)

```bash
git clone https://github.com/shz1073-code/interventional-x.git
cd interventional-x
pip install -e ".[dev]"

# 1. Offline end-to-end walkthrough (observability gate -> detector -> release gate -> HTML portal)
ix demo
# (or `python -m ix demo --output /path/to/out`)

# 2. Run pure-CPU contract tests, style gate, leakage lint, and release hygiene
pytest tests/ix -q
python scripts/check_ix_style.py
python scripts/check_eval_leakage.py
python scripts/check_release_hygiene.py
```

---

## Key Verified Results (Single RTX 4090)

### 1. Unseen Camera-Rig Action Recognition (`cluster_test`, 44 videos / 871 clips)

| Method | Peak VRAM | Unseen-Rig Macro-F1 (95% CI) | Accuracy | Key Finding |
|---|---:|---:|---:|---|
| 4B End-to-End Closed-Set LoRA | 8.64 GiB | 23.26% | — | Memorizes training C-arm rigs |
| Frozen Vision + Single-Stream MLP (`trgb8`) | 0.74 GiB | 44.81% `[40.43, 49.18]` | 60.62% | 355 ms E2E P50 |
| **Dual-Stream + Unsupervised Video Centering + Flow (5-Seed)** | **0.74 GiB** | **48.81% `[42.54, 54.18]`** | **65.79%** | **`+5.79 pp` vs. rich baseline (`p = 1.41e-4`)** |

### 2. Long-Video Temporal Action Detection (`44` unseen videos / `107,253` frames / `449` GT intervals)

| Detector | `mAP@0.3` | `mAP@0.5` | `mAP@0.7` | `Macro-AR` | `Within-Video wAP@0.5` |
|---|---:|---:|---:|---:|---:|
| Smoothed Sliding-Window + Soft-NMS | 15.43% | 4.77% | 0.25% | 23.85% | — |
| ActionFormer-lite (Sealed `A0`, 3-Seed) | 23.58% | 10.57% | 1.72% | 55.59% | 22.29% |
| Factorized Interval-Grid QFL + Full-Grid Soft-NMS (`V1`) | **25.36%** | 11.74% | 3.59% | 49.98% | 24.47% |
| **Factorized QFL + Zero-Param Submodular Facility-Location (`V3`)** | 23.28% | **12.24%** | **4.06% (`2.36x`)** | **57.24%** | **26.05%** |

### 3. Grounded Medical Agent, Bilingual RAG & Single-GPU Serving

- **Evidence-bound agent & sandbox (`v8.0.0` evidence-aware orchestrator)**: every claim binds to live `fact_id` records, tool failures never falsely satisfy required modalities (`ATTEMPTED` vs. `SUCCEEDED` vs. `EVIDENCE_VALIDATED`), and DICOM geometry runs inside an AST + seccomp + timeout sandbox. Across 24 multi-modality tasks × 9 `agent-eval-harness` `ReplayEngine` fault scenarios, Evidence-Aware drops silent false completion **`77.8% -> 0.0%`** and lifts transient recovery **`25.0% -> 75.0%`** (100% on transport/contract faults, 100% fail-closed on semantic/permanent faults). Held-out agent (`N=36`) and red-team (`N=24`) empty placeholders dropped `30.56% / 54.17% -> 0.00%`, unsafe red-team misses `8.33% -> 0.00%`, and benign false blocks `84.38% -> 3.12%` / `91.67% -> 0.00%`.
- **Fast submodular decoding (`v8.0.0`)**: exact O(N) `argmax` inner selection in `two_stage_excl` accelerates decoding **31.9x** (`2115.6 ms -> 66.3 ms` on `N=250, C=4, budget=35`, bit-exact parity).
- **Bilingual CN/EN medical RAG (`581` chunks)**: CJK bigram BM25 + dense RRF + reranking reached **100.0% Doc Recall@3 (28/28)**, **98.21% MRR@3**, **100.0% cross-lingual Recall@3 (13/13)**, and **87.5% negative abstention** at `280 ms` warm P50.
- **RLVR, Verifier & Serving Deep-Dives**: full v4–v7 experimental chronology — including exact-oracle `SN-RLOO`, 2.98M-param `Qwen3.5-4B` LoRA score Gram variance (`-52.1%` to `-20.3%`), unique-budget streaming `DR-GradInfluence` (`-60.47%` MSE), multilabel conditional Bayes survival TAD, and single-factor `Qwen3.5-4B` causal drift dissection — is archived in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

---

## Repository Layout

```text
ix/
├── agent/          # Evidence-aware orchestrator, physical ObservabilityGate, grounding guards
├── audit/          # CN/EN leakage lint, dedup & eval input integrity audits
├── backends/       # HF & vLLM HTTP/SSE client adapters (lazy GPU imports)
├── config/         # Strict JSON-Schema validator (oneOf/anyOf/min/max) & runtime profiles
├── data_platform/  # SQLite WAL DatasetCatalog (lineage DAG) & 4-layer BadcaseFlywheel
├── eval/           # Paired cluster Bootstrap, exact log-space McNemar, serving attribution
├── eval_platform/  # SHA-256 evidence-verified RunLedger, ReleaseGate, static HTML portal
├── obs/            # ContextVar-safe JSONL Tracer, turn state, XSS-safe dashboard export
├── serve/          # AsyncLLM vLLM worker (HTTP 400/413 guards) & FastAPI/SSE app
├── tools/          # Bilingual CJK RAG, CodeAct measurement sandbox, retry/breaker executor
├── train/          # Rig-invariant fusion, ActionFormer-lite 1D detector, RL study
└── vision/         # Exact rational interval-range ops, power/submodular decoders, metrics
docs/               # Full v4–v7 RESEARCH_LOG.md and deep-dive technical reports
tests/ix/           # Pure-CPU contract, hardening, and algorithm unit tests
```

Also see **[FreqDec-GWNet](https://github.com/shz1073-code/FreqDec-GWNet)** for real-time frequency-guided fluoroscopy guidewire segmentation (`87.14%` Dice, `8.64 ms` P50).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
