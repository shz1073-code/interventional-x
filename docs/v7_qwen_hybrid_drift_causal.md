# V7-3: Single-Factor Causal Dissection & Precision Attribution of Serving Drift in Qwen3.5-4B

> **Scope & Sample-Size Transparency:** All measurements run on real `Qwen3.5-4B` (32 hybrid layers: 24 Gated-DeltaNet `linear_attention` + 8 `full_attention`, Transformers 5.19.0 PyTorch fallback SDPA backend, RTX 4090) over authorized `cluster_dev` videos spanning all 7 unseen development rigs (`rig_000, rig_004, rig_010, rig_013, rig_021, rig_029, rig_030`). Shared split manifests are filtered by the pinned v6 loader; zero test videos are opened. Exact sample sizes per sub-experiment: **24 videos** (main BF16 single-factor dissection), **12 videos** (precision interventions `P0..P7` and FP32 vision study), **6 videos** (full-model FP32 closure), and **1 video (`refs[0]`)** (operator-only replay, controlled local 32-layer injection, and hook-free latency/VRAM benchmarks).

## 1. Executive Summary (Falsifying the V6 Intuition)

In v6, we observed `3.166%` (split-prefix) and `8.879%` (mixed-padding) final-layer relative L2 drift on `Qwen3.5-4B` and hypothesized that Gated-DeltaNet chunk-vs-recurrent state updates were the primary culprit. **V7-3's single-factor causal dissection cleanly falsifies that hypothesis and identifies the dominant drift mechanism on this Transformers reference backend:**

1. **Tight Reference Harness (`N = 24`):** Frozen-embedding parity (`R1_parity`) and full-prefill cache allocation (`F3a_cache_full`) both achieve **`0.000%` median final hidden-state rel-L2**, **`1.07e-9` median KL**, and **`100.0%` Top-1 agreement** (with a small non-zero `0.0625` P95 logit L∞ difference from BF16 `lm_head` path formatting).
2. **Gated-DeltaNet Operator Myth Busted (`N = 1` Replay, `N = 12` `P6`):** Replaying `torch_chunk_gated_delta_rule` vs `torch_recurrent_gated_delta_rule` on identical captured `(q, k, v, g, beta)` inputs at layers `L00, L16, L30` yields only **`2.60e-7` to `9.48e-6` output rel-L2** and **`1.17e-6` to `1.91e-6` state rel-L2** (with `chunk` vs `split-8` state rel-L2 `1.50e-7` to `1.78e-7`) because the PyTorch fallback already maintains its recurrent state in **FP32**. Forcing identical sequential recurrence on both paths (`P6`) increases single-video latency **9.15×** (`103.2 -> 944.6 ms`) while leaving `F3b` split-cache drift largely intact (`5.322% -> 4.637%`).
3. **Hidden Dominant Culprit — Vision Encoder Batching (`V2_vision_only`):** Batching *only* the BF16 vision encoder (`batch=1 -> batch=4`) while running the LM strictly at `batch=1` produces **`10.444%` median final hidden drift**, **`0.01416` median KL**, and **`66.7%` Top-1 agreement** (`N = 24`) — **more than 2× larger than every LM-side factor (`F1, F2, F3b` = `4.842%–5.127%`)**. On the `N = 12` vision-amplification subset, batching the BF16 vision encoder perturbs the full multimodal input embedding tensor by **`4.723%` median rel-L2**, which the 32-layer LM amplifies by **`2.05×` median per-video ratio** into **`10.975%` final hidden drift** (`66.7%` Top-1).
4. **Controlled Per-Layer Local Injection Exposes Distributed BF16 Rounding (`N = 1`, 32 Layers):** Measuring `||f_l^B(h_{l-1}^A) - f_l^A(h_{l-1}^A)||` on identical incoming hidden states shows **`full_attention` (`0.642%` under batch=4, `0.329%` under left-pad=31) injects 1.5× and 1.9× more local error per layer than `linear_attention` (`0.429%` / `0.169%`)**, while token-wise MLP injects `0.393%` under batch=4 and exact `0.000%` under left-padding. Consequently, single-block FP32 interventions (`P3, P5, P7`) each cut LM drift by only `0.1–0.7 pp`, and **`P4` (`FP32 causal_conv1d`) actually increases `F1` (`5.055% -> 5.346%`) and `F2` (`4.611% -> 4.807%`)**.
5. **FP32 Vision Stabilization & Full-FP32 Causal Closure:**
   - **FP32 Vision Encoder (`N = 12`, LM stays BF16):** Cuts visual-embedding batch=4 drift **391× (`4.723% -> 0.0121%`)**, reduces `V2` batch=4 vs batch=1 final drift from `10.975% -> 4.450%`, cuts batch-consistency KL **4.69× (`0.01378 -> 0.00294`)**, and achieves **`100.0%` internal Top-1 consistency (`batch=1` vs `batch=4` under FP32 vision)**, with single-video `batch=1` vision latency `25.41 -> 23.82 ms` (`−6.3%`). **Important caveat:** FP32 vision shifts the single-sample reference output relative to BF16 (`fp32_vs_bf16_b1_median_kl = 0.02213`), so `100%` Top-1 measures batch-size consistency of the FP32-vision model rather than preservation of original BF16 predictions.
   - **Full FP32 Causal Closure (`N = 6`):** Collapses *every* serving-path drift (`F1`, `F2`, `F3b`, `V1`, `V2`) to **`0.0005%–0.0034%` median rel-L2** and **`1.18e-10`–`6.02e-10` median KL** (`100.0%` Top-1 across all 6 videos; roughly `17.7M×` to `27.5M×` KL reduction relative to the 24-video BF16 baselines, and `19.7M×`–`21.8M×` relative to the 12-video BF16 baselines).

## 2. Single-Factor Causal Dissection (`N = 24` Dev Videos, 7 Unseen Rigs, BF16 P0)

| Factor | Isolated Mechanism | Median Rel-L2 | Median KL | P95 Logit L∞ | Top-1 Agreement |
|---|---|---:|---:|---:|---:|
| `R1_parity` | Frozen `inputs_embeds` single-sample parity | **0.000%** | `1.1e-9` | 0.0625 | **100.0%** |
| `F3a_cache_full` | Cache allocation (full prefill, no split) | **0.000%** | `1.1e-9` | 0.0625 | **100.0%** |
| `F1_ident_b4` | Pure LM batch=4 (4 identical copies, 0 pad) | 4.842% | 0.002543 | 0.9548 | 87.5% |
| `F1_distinct_b4` | Pure LM batch=4 (4 distinct videos, 0 pad) | 4.842% | 0.002543 | 0.9548 | 87.5% |
| `F2_leftpad31` | Pure left-pad=31 (batch=1, identical M-RoPE) | 5.045% | 0.003366 | 0.8521 | 83.3% |
| `F3b_split_cache` | Split prefix cache + 8 cached decode steps | 5.127% | 0.003030 | 0.9148 | 87.5% |
| **`V2_vision_only`** | **Vision encoder batch=4 ONLY (LM batch=1)** | **10.444%** | **0.014160** | **1.9824** | **66.7%** |
| **`V1_vision_b4`** | **Vision encoder batch=4 + LM batch=4** | **10.730%** | **0.012690** | **1.8123** | **58.3%** |

*Note:* Identical aggregate statistics across `F1_ident_b4` and `F1_distinct_b4` are consistent with absence of cross-sample semantic interaction in this batched LM test (pure batch-size-dependent BF16 kernel dispatch), though aggregate equality alone does not prove bitwise per-element invariance.

## 3. Operator-Only Replay & Controlled Local Per-Layer Injection (`N = 1`, `refs[0]`)

### 3.1 Identical-Input Gated-DeltaNet Replay (`chunk` vs `recurrent` vs `split-8`)

| Layer | `chunk` vs `recur` Output Rel-L2 | `chunk` vs `recur` State Rel-L2 | `chunk` vs `split-8` Output Rel-L2 | `chunk` vs `split-8` State Rel-L2 | State Dtype |
|---|---:|---:|---:|---:|---|
| `L00` | `2.60e-7` | `1.48e-6` | `1.04e-6` | `1.50e-7` | `torch.float32` |
| `L16` | `3.47e-6` | `1.17e-6` | `3.47e-6` | `1.78e-7` | `torch.float32` |
| `L30` | `9.48e-6` | `1.91e-6` | `9.48e-6` | `1.61e-7` | `torch.float32` |

### 3.2 Controlled Local Per-Layer Injection (`||f_l^B(h_{l-1}^A) - f_l^A(h_{l-1}^A)||`, 32 Layers)

| Sub-block Family | Layer Count | `F1` (Batch=4) Mean Local Rel-L2 | `F2` (Left-Pad=31) Mean Local Rel-L2 |
|---|---:|---:|---:|
| `full_attention` (`L3, 7, 11, 15, 19, 23, 27, 31`) | 8 | **0.642%** | **0.329%** |
| `linear_attention` (24 Gated-DeltaNet layers) | 24 | 0.429% | 0.169% |
| `mlp` (SwiGLU feed-forward) | 32 | 0.393% | **0.000%** |

## 4. Reversible Precision Interventions (`P0..P7`), FP32 Vision & Full FP32 Closure

| Arm | Intervention (`N` videos) | `F1` Rel-L2 | `F2` Rel-L2 | `F3b` Rel-L2 | `V2` Rel-L2 / Top-1 | Hook-Free Latency (`N=1`) | Peak Alloc VRAM (`N=1`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `P0` | Native BF16 (`N=12`) | 5.055% | 4.611% | 5.322% | 10.975% / 66.7% | 103.2 ms (vis b1: 25.4 ms) | 8.66 GiB |
| `P1` | Negative control: FP32 state wrapper (`N=12`) | 5.055% | 4.611% | 5.322% | — | — | — |
| `P2` | Positive sensitivity: BF16 state rounding (`N=12`) | 5.055% | 4.611% | 5.046% | — | — | — |
| `P3` | FP32 `linear_attn` projections (`N=12`) | 4.535% | 4.290% | 4.587% | — | 107.7 ms (+4.4%) | 8.67 GiB |
| `P4` | FP32 `causal_conv1d` (`N=12`, **worsens F1/F2**) | 5.346% | 4.807% | 5.259% | — | 104.2 ms (+1.0%) | 8.66 GiB |
| `P5` | FP32 delta output through gated RMSNorm (`N=12`) | 4.721% | 4.510% | 4.657% | — | 103.5 ms (+0.3%) | 8.67 GiB |
| `P6` | Force sequential recurrence on both paths (`N=12`) | 5.172% | 4.711% | 4.637% | — | **944.6 ms (9.15×)** | 8.62 GiB |
| `P7` | FP32 `full_attn` projections (`N=12`) | 4.990% | 4.303% | 4.645% | — | 104.7 ms (+1.5%) | 8.67 GiB |
| **FP32 Vision** | **Vision encoder FP32, LM BF16 (`N=12`)** | — | — | — | **4.450% / 100.0%*** (embed **0.0121%**, −391×) | vis b1: **23.8 ms (−6.3%)** | *unmeasured* |
| **Full FP32** | **Full model FP32 causal closure (`N=6`)** | **0.0006%** | **0.0005%** | **0.0006%** | **0.0033% / 100.0%** (KL `6.0e-10`) | 102.8 ms** | 17.06 GiB |

*\*`100.0%` Top-1 under FP32 Vision measures internal batch=1 vs batch=4 consistency; single-sample `fp32_vs_bf16_b1_median_kl = 0.02213`.*
*\*\*Scope caveat:* All results are measured on the Transformers 5.19.0 PyTorch fallback Gated-DeltaNet path (without `flash-linear-attention` / `causal_conv1d` CUDA kernels), where single-sample forward latency is Python/kernel-launch bound (`~103 ms` in both BF16 and FP32). Fused FLA/vLLM production engines would exhibit different latency tradeoffs and should be benchmarked separately before adopting FP32 or micro-batched vision prefill in production serving.
