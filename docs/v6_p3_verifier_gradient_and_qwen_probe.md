# v6 Technical Report (Pillar 3) — Verifier-Induced Policy-Gradient Error, Influence-Weighted Auditing & Qwen3.5-4B 32-Layer Drift Probe

## 1. Exact Verifier Error Propagation & Gradient-Influence Selective Verification

For any reward-linear grouped policy-gradient estimator $\hat g = A R$ (`REINFORCE`, `RLOO`, `SN-RLOO`, `CovShrink-SN`, `Dr.GRPO`), noisy verifier error $\varepsilon = \tilde R - R$ with conditional mean $\mu_\varepsilon$ and covariance $\Sigma_\varepsilon$ incurs exact conditional gradient MSE (**Theorem B**, verified against exact $2^G$ enumeration to `< 1e-12` in `ix/v6/verifier_theory.py`):

$$\mathbb{E}\!\left[\|A\varepsilon\|_2^2 \mid \text{group}\right] = \|A\mu_\varepsilon\|_2^2 + \operatorname{tr}(A\Sigma_\varepsilon A^\top).$$

For nonlinear `GRPO-StdNorm`, exact $2^G \times K^G$ enumeration separates intrinsic GRPO standardization bias from verifier-induced bias. To eliminate verifier bias without distorting the objective (unlike threshold abstention $m(x,a)\tilde R$), define doubly-robust selective auditing $R_i^{\mathrm{corr}} = q_i + \frac{I_i}{\rho_i}(R_i - q_i)$ with $I_i \sim \mathrm{Bernoulli}(\rho_i)$. Under expected audit budget $\sum_i \rho_i = B$, exact water-filling minimization of conditional correction MSE $\sum_i \|A_i\|_2^2 \frac{1-\rho_i}{\rho_i}\sigma_i^2$ yields:

$$\rho_i^* = \mathrm{clip}\!\left(c\,\|A_i\|_2\,\hat\sigma_i,\; \rho_{\min},\; 1\right),$$

allocating audits by **expected gradient-MSE reduction per audit** rather than verifier uncertainty $\hat\sigma_i$ alone.

## 2. The Real-Qwen `Full-BCE` vs `Full-BT-Margin` Gradient Counterexample (`ix/v6/run_p3_verifier_study.py`)

Evaluating real `Qwen3.5-4B` video-verifier trajectories (`12` eval sources / `5` rigs / `72` trajectories, `mine`-only verifier fitting) on a 6-action visual trajectory selector:

| Verifier | Clean Pair Win | Top-1 Clean | Degraded Above-Mean Adv | Exact Init Grad Cosine | SN-RLOO MSE | 5-Seed Online RL True Utility |
|---|---:|---:|---:|---:|---:|---:|
| `True-Oracle` | 100.0% | 100.0% | 0/60 | `+1.0000` | 0.108 | `63.17% ± 0.61%` |
| `Qwen-Greedy` | 8.3% | 0.0% | 35/60 | `-0.7002` | 1.171 | `11.67% ± 0.18%` (`HackGap +87.5 pp`) |
| `Qwen-Expected` | 35.0% | 0.0% | 39/60 | `-0.7149` | 0.608 | `11.15% ± 0.08%` (`HackGap +70.6 pp`) |
| `Funnel-Rules` | 86.7% | 66.7% | 15/60 | `-0.1090` | 0.227 | `3.34% ± 0.29%` (`HackGap +45.3 pp`) |
| **`Full-BT-Margin`** | **90.0%** | **83.3%** | **18/60** | **`+0.5674`** | 0.139 | **`43.75% ± 1.37%`** |
| **`Full-BCE`** | **90.0%** | **83.3%** | **8/60** | **`+0.8164`** | **0.113** | **`49.88% ± 0.77%`** |
| `Physical-Only-BCE` (control) | 90.0% | 83.3% | 9/60 | **`+0.8497`** | 0.113 | **`49.96% ± 1.03%`** |

- **Core finding**: `Full-BCE` and `Full-BT-Margin` achieve **identical** pairwise win rate (`90.0%`), Top-1 (`83.3%`), and threshold-0.5 degraded admission (`1/60`), yet `Full-BT-Margin` degrades initial expected gradient cosine by `-0.249` (`+0.8164 -> +0.5674`) and reduces 5-seed selector true utility by **`-6.13 pp`** (`49.88% -> 43.75%`).
- **Honest physical-only falsification**: `Physical-Only-BCE` (using only L0+L1 features, zero VLM features in the reward model) matches or slightly exceeds `Full-BCE` (`GradCos +0.8497`, `TrueUtil 49.96%`). On controlled low-level corruptions—where uniform 4-frame sampling also misses localized 2-frame blackouts visible to L0—adding Qwen features yields **no demonstrated incremental gain** over physical signals.
- **Pairwise position bias & sample-size honesty**: across 60 swapped pairs (`pairs.jsonl`), additive log-odds decomposition yields median positional bias $|b| = 6.67$ vs content signal $|d| = 0.203$ (**`32.8×`** dominance, `0` B-selections under uniform sampling; `19.7×` under adaptive). Even with `0` errors on `12` independent sources (`5` rigs), exact one-sided 95% Clopper-Pearson UCBs are `22.1%` (`45.1%`), requiring $\ge 29$ independent units for a `< 10%` UCB.

## 3. Budgeted `DR-GradInfluence` Conditional MSE Sweep & Disclosure

On sampled `SN-RLOO` rollout groups using noisy `Qwen-Expected`, `DR-GradInfluence` strictly reduces conditional audit-induced gradient MSE across all expected per-occurrence audit rates:

| Expected Per-Occurrence Audit Rate | `DR-Uniform` MSE | `DR-Uncertainty` MSE | **`DR-GradInfluence` MSE** | vs Uniform | vs Uncertainty |
|---:|---:|---:|---:|---:|---:|
| **10%** | 1927.96 | 1982.58 | **1722.08** | **`-10.7%`** | **`-13.1%`** |
| **20%** | 856.87 | 884.18 | **753.93** | **`-12.0%`** | **`-14.7%`** |
| **30%** | 499.84 | 518.05 | **431.21** | **`-13.7%`** | **`-16.8%`** |
| **50%** | 214.22 | 225.14 | **172.58** | **`-19.4%`** | **`-23.3%`** |

**Mandatory disclosure on online utility & label budget**: in the 5-seed online selector (`3,840` action occurrences drawn from a finite `72`-trajectory pool), all three 20% per-occurrence DR policies recovered near-oracle utility (`DR-Uniform 62.30%`, `DR-Uncertainty 62.05%`, `DR-GradInfluence 62.25%` vs `Qwen-Expected 11.15%`, `Abstain 11.42%`). Because `71–72/72` distinct trajectories were audited across repeated draws, this demonstrates **per-occurrence variance reduction**, NOT 80% unique-label savings; and `DR-GradInfluence` does not outperform `DR-Uniform` on final selector utility here.

## 4. Real `Qwen3.5-4B` 32-Layer Transformers Reference Drift & Source-Disjoint 7-Action Probe (`ix/v6/run_p3_qwen_probe.py`)

Instrumenting all 32 decoder layers of local `Qwen3.5-4B` (`24 linear_attention` + `8 full_attention`, Hugging Face Transformers BF16 SDPA reference probe — NOT a vLLM runtime benchmark) on 6 real development video clips with identical active tokens:
- **Split prefix-cache decode** (`chunk_gated_delta_rule` -> `fused_recurrent_gated_delta_rule`): linear-layer mean rel-L2 `2.269%`, full-layer mean `2.366%`, final `L31` `3.166%`, logit `KL = 0.00141`, `Linf = 0.378`, Top-1 agreement `6/6`.
- **Mixed-padding `batch=4` (measured on aligned left-padded row 3)**: linear-layer mean `3.976%`, full-layer mean `4.422%`, final `L31` `8.879%`, logit `KL = 0.00664`, `Linf = 1.294`, Top-1 agreement `6/6`.
- **Corrected source-disjoint 7-action reason-head logit-space PG audit** (24 adaptive-sampled pixel-observable trajectories across 4 sources split 2 pilot / 2 unseen eval; full `248,320`-vocab $O(V)$ score-norm feasibility verified with mean Gini `0.8541`): `CovShrink-RLOO / CovShrink-SN` cut exact logit-space variance against `RLOO / SN-RLOO / REINFORCE / GRPO-StdNorm` across $G \in \{2,3,4,8\}$ (`G=2: 0.0468` vs `0.1113`; `G=4: 0.0221/0.0223` vs `0.0298/0.0316`; `G=8: 0.0105/0.0106` vs `0.0116/0.0124`, `7.3×` lower MSE than `GRPO-StdNorm 0.0770`), while `CovShrink-RLOO` slightly outperformed `CovShrink-SN` and biased `Dr.GRPO` had lower MSE (`0.0099`).

*Scope caveats*: selector features are transductive over the 12 eval sources; online arms use distinct RNG offsets; Qwen drift hooks measure cumulative decoder-layer differences in Transformers BF16 without isolating kernel vs padding vs attention-type causality.
