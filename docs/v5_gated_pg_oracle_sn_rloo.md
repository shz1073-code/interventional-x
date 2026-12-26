# v5 Technical Report — Exact-Oracle Gated Policy-Gradient Audit & Score-Norm Optimal LOO Baseline (`SN-RLOO`)

## 1. Motivation & Confound Elimination

In RLVR and multimodal post-training, policies optimize gated rewards $r(x, a) = g(x, a)\,s(x, a)$ combining a binary verifiable gate $g \in \{0, 1\}$ with a continuous quality/class weight $s > 0$. Prior `P2-a` comparisons had 6 experimental confounds (1 seed, unequal KL, asymmetric model selection, training-mode dropout distorting PPO ratios).

In `ix/train/gated_pg_oracle.py`, we eliminate every confound (5 seeds `42, 101, 202, 303, 404`, deterministic `eval`-mode dropout during rollout/ratio computation, identical KL `beta = 0.05`, identical `final` and `best_dev` reporting) and leverage the 6-action `trgb8` environment's **exact analytical full-parameter policy gradient oracle**:
$$\nabla_\theta J(\theta) = \mathbb{E}_x\left[\sum_{a=1}^{6} \pi_\theta(a \mid x)\,r(x, a)\,\nabla_\theta \log\pi_\theta(a \mid x)\right].$$

## 2. Three Mathematical Findings

1. **Algebraic Collapse of Naive Gate-Decomposed LOO Estimators**:
   Writing $\hat g = \frac{1}{G}\sum_i [\hat\mu_{-i}(g_i - \hat p_{-i}) + g_i(s_i - \hat\mu_{-i})]\nabla\log\pi_i$ expands identically to $\frac{1}{G}\sum_i [g_i s_i - \hat\mu_{-i}\hat p_{-i}]\nabla\log\pi_i$, matching `RLOO` bit-for-bit (`< 1e-12` in unit tests and `0.36972 == 0.36972` across 5-seed full-parameter audits).
2. **Closed-Form Zero-Extra-Backward Score-Norm Optimal LOO Baseline (`SN-RLOO`)**:
   The theoretical minimum-variance unbiased baseline weights each action by its squared score norm $\|\nabla_\theta \log\pi(a|x)\|_2^2$. For any softmax policy $\pi = \text{softmax}(z)$, the exact logit score norm has the closed form:
   $$\|g_z(a)\|_2^2 = \|e_a - \pi\|_2^2 = 1 - 2\pi_a + \|\pi\|_2^2 \in (0, 2).$$
   The leave-one-out estimator
   $$\hat b^{\text{SN}}_{-i} = \frac{\sum_{j \ne i} r_j \|e_{a_j} - \pi\|_2^2}{\sum_{j \ne i} \|e_{a_j} - \pi\|_2^2}$$
   requires **zero extra forward/backward passes** and is **strictly unbiased** ($\mathbb{E}[\hat b^{\text{SN}}_{-i}\nabla\log\pi(a_i|x)] = 0$).
3. **Exact-Enumeration Group-Size Phase Transition**:
   Enumerating all $K^G$ tuples on a skewed policy `(0.7, 0.2, 0.1)` proves that `SN-RLOO` is NOT universally lower-variance at tiny group sizes (`G = 3`: variance `0.07653` vs RLOO `0.06673`, `+14.7%` due to denominator variance), but cuts variance by **`-54.4%`** at standard RLVR group sizes (`G = 8`: `0.00804` vs `0.01765`).

## 3. Empirical Results on RTX 4090 (5 Seeds, 256 MC Draws, Full `H1` Parameter Metric)

### 3.1 Exact Oracle Gradient Geometry (`cluster_dev`, 5-Seed Mean)

| Estimator | `G=4` Var / MSE | `G=8` Var / MSE | `G=16` Var / MSE | `G=16` Cosine | `G=16` RelBias | Minority Grad Share |
|---|---:|---:|---:|---:|---:|---:|
| `REINFORCE` | 0.2356 / 0.2356 | 0.1175 / 0.1175 | 0.0587 / 0.0587 | 1.0000 | 0.0000 | 78.60% |
| `GRPO-StdNorm` | 1.4456 / 3.5152 | 0.9724 / 4.3593 | 0.5859 / **4.9609** | **0.5752** | **2.9699** | **44.47% (`-34.1 pp`)** |
| `Dr.GRPO` | 0.2080 / 0.2433 | 0.1199 / 0.1285 | 0.0637 / 0.0659 | 1.0000 | 0.0625 | 78.60% |
| `RLOO` | 0.3697 / 0.3697 | 0.1565 / 0.1565 | 0.0724 / 0.0724 | 1.0000 | 0.0000 | 78.60% |
| `Naive-Gate-Decomp` | 0.3697 / 0.3697 | 0.1565 / 0.1565 | 0.0724 / 0.0724 | 1.0000 | 0.0000 | 78.60% |
| **`SN-RLOO` (Ours)** | 0.4092 / 0.4092 | **0.1406 / 0.1406** | **0.0479 / 0.0479 (`-33.9%` vs RLOO)** | **1.0000** | **0.0000** | **78.60%** |
| `Asym-Gate-Scale` (`2:1`) | 1.2490 / 1.6165 | 0.6047 / 1.0885 | 0.2908 / 0.8179 | 0.9991 | 0.9741 | 78.45% |
| `Opt-Logit` (Oracle Upper) | 0.0824 / 0.0824 | 0.0419 / 0.0419 | 0.0209 / 0.0209 | 1.0000 | 0.0000 | 78.60% |
| `Opt-Theta` (Full-Net Upper) | 0.0823 / 0.0823 | 0.0419 / 0.0419 | 0.0209 / 0.0209 | 1.0000 | 0.0000 | 78.60% |

- **Pass-rate sweep (`G = 8`)**: at `p = 0.6`, `SN-RLOO` cuts variance **`-41.1%`** vs `RLOO` (`0.2526 -> 0.1487`) while `GRPO-StdNorm` explodes to `MSE = 237.57` (`cos = 0.525`).
- **Logit surrogate fidelity**: `Opt-Logit` (`0.02093`) captures **`99.9%`** of exact full-network `Opt-Theta` (`0.02091`).

### 3.2 Confound-Free 5-Seed Policy Optimization (`cluster_dev` & Locked `cluster_test`)

| Method | Dev `best_dev` F1 | Test `best_dev` F1 (Mean ± SD) | Test `final` F1 (Mean ± SD) |
|---|---:|---:|---:|
| `SFT-Ref` | 49.65% ± 0.85% | 42.41% ± 1.57% | 42.41% ± 1.57% |
| `GRPO-StdNorm` | 49.86% ± 0.70% | 41.91% ± 1.62% (`-0.50 pp`) | 42.39% ± 1.95% |
| `Dr.GRPO` | 49.94% ± 0.50% | 42.76% ± 1.72% (`+0.35 pp`) | 42.69% ± 1.83% |
| `RLOO` | 50.27% ± 1.38% | 42.99% ± 2.09% (`+0.58 pp`) | 42.03% ± 1.44% |
| **`SN-RLOO` (Ours)** | **50.44% ± 0.90%** | **43.92% ± 0.87%** (`+1.51 pp`, **-58% SD vs RLOO**) | 42.79% ± 1.85% |
| `Asym-Gate-Scale` | 49.97% ± 1.02% | 43.53% ± 2.12% (`+1.12 pp`) | **43.55% ± 2.15%** |

*Honest note*: running 25 online RL epochs without early stopping degrades `final` dev F1 across all methods (`46.6–47.1%` vs `49.65%` SFT), underscoring the necessity of KL control and dev checkpointing on small 110-video cohorts.
