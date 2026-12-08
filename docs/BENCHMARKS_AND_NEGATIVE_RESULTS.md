# Benchmarks, Ablations, and Honest Negative Results

All measurements below were collected on a single local NVIDIA RTX 4090 (24 GiB VRAM) under strict serial GPU admission, isolated offline containers, and SHA256-frozen benchmarks. Overlapping denominators are reported separately and never summed.

## 1. CathAction Observability Audit (N = 5,176 Clips, Zero Extra Labeling)

| Original Split | Subset | Clips | `exact_frozen` (<0.001) | Pixel-Identical (16/16) | `near_frozen` (<0.05) | `observable` (>=0.05) |
|---|---|---:|---:|---:|---:|---:|
| `train` (`1920x1200`) | `class_0..4` | 1,681 | 14 (0.83%) | 13 | 0 | 1,667 (99.17%) |
| `internal_dev` (`1920x1200`) | `class_0..4` | 382 | 12 (3.14%) | 2 | 0 | 370 (96.86%) |
| `external_test` (`99.3% 512x512`) | `class_0..4` | 435 | **243 (55.86%)** | **228 (52.41%)** | 40 (9.20%) | **152 (34.94%)** |
| `external_test` | All clips | 1,109 | 531 (47.88%) | 501 (45.18%) | 74 (6.67%) | 504 (45.45%) |

## 2. Rig-Cluster Holdout vs. Cross-Domain External Benchmarks

- **Strict Rig-Cluster Split** (32 connected components on 192 high-res videos; 0 cross-split edges; max cross-split cosine `0.9898`): `cluster_train` (2,394) / `cluster_dev` (802) / `cluster_test` (871).
- **`trgb8__H1-MLP-Diff`** (frozen 333M `Qwen3_5VisionModel`, `0.74 GiB` peak VRAM, `355.18 / 452.10 ms` E2E P50/P95):
  - `cluster_test (871)`: **44.81% [40.43, 49.18]** Macro-F1
  - `external_all (1109)` (independently trained official protocol): `12.94% [12.10, 13.97]`
  - `external_observable (504)` (same predictions evaluated on pixel-observable subset): `15.14% [12.81, 18.10]`
- **Closed-Set 4B LoRA (`B4` gray8 / `B5` trgb8, 30-min budget, `8.64 GiB` VRAM)**:
  - `cluster_test`: `23.26%` (`B4`) / `20.77%` (`B5`) — dominated by `-21.55 pp` (`p=2.97e-13`) and `-24.04 pp` (`p=5.52e-40`).

## 3. Bilingual Medical Document RAG (36 Frozen Queries: 28 Positive, 13 Cross-Lingual, 8 Negative)

| Config | Doc Recall@3 | MRR@3 | EvidenceHit@3 (28) | Cross-Lingual Doc@3 (13) | Negative Abstention (8) | Warm P50/P95 |
|---|---:|---:|---:|---:|---:|---|
| `A1_bm25_char` | 53.57% | 54.76% | 53.57% (15/28) | 7.69% | 0.00% | 9.3 / 12.8 ms |
| `A2_dense` | 96.43% | 89.29% | 82.14% (23/28) | 92.31% | 0.00% | 26.7 / 27.5 ms |
| `A3_char_rrf` | 80.36% | 72.62% | 71.43% (20/28) | 61.54% | 0.00% | 36.0 / 40.0 ms |
| `A3_bigram_equal_aux` | 91.07% | 82.74% | 78.57% (22/28) | 84.62% | 0.00% | 37.4 / 41.7 ms |
| `A4_char_rerank_guard` | 92.86% | 92.86% | 92.86% (26/28) | 84.62% | 87.50% (7/8) | 278.2 / 394.2 ms |
| **`A4_bigram_rerank_guard`** | **100.00%** | **98.21%** | **92.86% (26/28)** | **100.00% (13/13)** | **87.50% (7/8)** | **280.0 / 392.8 ms** |

## 4. Documented Negative Results & Rejected Candidates

1. **Visual Case-RAG (Rejected)**: Frozen encoder cosine anisotropy (`0.98–0.999`) degraded dev entity-motion agreement from `5/12` to `2/12` despite `0/51` static false positives.
2. **Closed-Set 4B LoRA Action Layer (Rejected)**: Dominated on accuracy, latency, and VRAM (`11.7×` VRAM, `-21.5 to -24.0 pp` Macro-F1) by frozen vision + `H1-MLP-Diff`.
3. **Agentic RLVR Hard Output Mask (Rejected for Production)**: Single-GPU GRPO (`G=4`, 40 updates, `9.66 GiB`) cut raw claim conflicts `28/40 → 20/40`, but the experimental hard output gate over-blocked `32/40` responses — motivating our fine-grained `GroundedSlotGuard` calibration.
4. **vLLM Throughput / Prefix Caching Auto-Promotion (Rejected Pending Isolation)**: 2×2 orthogonal attribution proved `prefix_cache=True` (`-75 pp`) and `max_num_seqs=4` (`-25 pp`) independently cause multimodal LoRA motion-slot drift, whereas `deterministic (seq=1, prefix=False)` held `100.00%` exact consistency across `C=1/4`.
5. **Smoothing in Long-Video Localization (Candidate Only)**: Improved `mAP@0.3` (`12.87% → 15.43%`) and `Proposal mAP@0.3` (`31.26% → 41.97%`), but reduced strict-boundary `mAP@0.7` (`0.52% → 0.25%`) and `Macro-AR` (`31.27% → 23.85%`).
