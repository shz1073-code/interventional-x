# v6 Technical Report (Pillar 1) — Exact Finite-Group LOO Variance Decomposition, Covariance-Aware Shrinkage & Autoregressive Sequence Oracles

## 1. Exact Finite-Group LOO Trace-Variance Decomposition

For a fixed prompt and conditionally IID rollouts $X_1, \dots, X_G$ with full-parameter score vectors $S_i = \nabla_\theta \log\pi_\theta(X_i)$, rewards $R_i$, and any symmetric detached leave-one-out baseline $b(X_{-i})$, define $\hat g_b = \frac{1}{G}\sum_{i=1}^G S_i(R_i - b(X_{-i}))$, $\mu = \mathbb{E}\|S\|^2$, $b^* = \mathbb{E}[\|S\|^2 R]/\mu$, and $g = \mathbb{E}[SR]$. Under finite second moments and $\mu > 0$:

$$\operatorname{tr}\operatorname{Cov}(\hat g_b) = V_{\mathrm{oracle}} + \frac{\mu}{G}\mathbb{E}\!\left[(b - b^*)^2\right] + \frac{G-1}{G}\mathbb{E}_Z\!\left\|\mathbb{E}_X[S(X)b(X, Z)]\right\|^2,$$

where $V_{\mathrm{oracle}} = (\mathbb{E}[\|S\|^2(R-b^*)^2] - \|g\|^2)/G$ and $Z$ denotes the $G-2$ shared peers. For any additive symmetric LOO baseline $b_f(X_{-i}) = \alpha_0 + \frac{1}{G-1}\sum_{j \ne i} f(X_j)$, score centering drops $Z$ completely, giving the closed form:

$$\operatorname{tr}\operatorname{Cov}(\hat g_{b_f}) = V_{\mathrm{oracle}} + \frac{\mu}{G}\!\left[(\alpha_0 + \mathbb{E}[f] - b^*)^2 + \frac{\operatorname{Var}(f)}{G-1}\right] + \frac{1}{G(G-1)}\|\mathbb{E}[Sf]\|^2.$$

**Reinterpreting the v5 small-$G$ phase transition**: on the real 5-seed `H1` network (`ix/v6/run_p1_h1_study.py`, **zero Monte Carlo noise** via exact multinomial histogram integration over up to $\binom{G+5}{5} = 20{,}349$ histograms at $G=16$, maximum formula relative error $\le 4.9\times 10^{-13}$):
- At $G=4$, `SN-RLOO` already achieves **lower baseline estimation MSE** than `RLOO` (`23.954` vs `25.529`), yet its **shared-sample peer covariance** more than doubles (`4.347 -> 10.723`), pushing total variance above `RLOO` (`44.991` vs `40.191`).
- Unregularized shift-equivariant `CV-SN-RLOO` ($\lambda=1$) was cleanly falsified (`755.16` at $G=3$, `362.73` at $G=4$) because dividing by deterministic $\mathbb{E}[w] = 1 - \|\pi\|_2^2$ amplifies variance on low-entropy SFT states.

## 2. Covariance-Aware Shrinkage (`CovShrink-SN`) & Exploratory `Gini-CovShrink-SN`

Shrinking any detached symmetric LOO baseline toward a fixed prior $b_0$ via $b_\gamma = b_0 + \gamma(b - b_0)$ yields an exact quadratic variance objective $V(\gamma) - V(0) = (a\gamma^2 - 2d\gamma)/G$ with constrained optimum $\gamma^* = \mathrm{clip}(d/a, 0, 1)$, where $a = \mu[(\mathbb{E}[b]-b_0)^2 + \operatorname{Var}(b)] + (G-1)C_b$ and $d = \mu(\mathbb{E}[b]-b_0)(b^* - b_0)$. Using a pre-sampling coefficient preserves strict unbiasedness ($\|\mathbb{E}[\hat g] - g\|^2 < 10^{-24}$).

Because SFT is much more confident on training data (Gini impurity $1-\|\pi\|_2^2$ median `0.0035`, P75 `0.0246`) than on unseen dev rigs (median `0.0720`, P75 `0.3993`), a single global train-fitted $\gamma$ (`CovShrink-SN`) excelled at $G \in \{2,3,4,8\}$ but exceeded `SN-RLOO` by `+8.71%` at $G=16$ (`6.035` vs `5.552`, violating our pre-registered `2%` large-$G$ guard). Motivated by this observed shift, our **exploratory** `Gini-CovShrink-SN` (`ix/v6/gini_shrink.py`) conditions $\gamma_b$ on observable policy Gini impurity using fixed absolute bins `[<0.05, 0.05-0.20, 0.20-0.45, >=0.45]` whose bin coefficients are fitted strictly on training pilots (FP64):

| $G$ | `REINFORCE` | `RLOO` | `SN-RLOO` | Global `CovShrink-SN` | Exploratory `Gini-CovShrink-SN` | `OracleGamma` Upper | `Gini - SN` 95% Rig CI (10k) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2** | 56.431 | 123.542 | 123.542 | 52.206 | **50.456** | 49.505 | `[-84.085, -58.644]` |
| **3** | 37.621 | 60.781 | 68.843 | 34.461 | **32.356** | 30.935 | `[-41.602, -29.369]` |
| **4** | 28.216 | 40.191 | 44.991 | 25.651 | **23.382** | 21.866 | `[-24.536, -17.369]` |
| **8** | 14.108 | 17.012 | 15.800 | 12.534 | **10.386** | 9.187 | `[-6.208, -4.205]` |
| **16** | 7.054 | 7.890 | 5.552 | 6.035 | **4.463 (`-19.6%`)** | 3.819 | `[-1.303, -0.783]` |

## 3. Controlled 13-Arm Online RL Optimization Diagnosis (`V6-1C`, 5 Seeds, `cluster_dev`)

| Arm | Ep-0 F1 | Ep-1 F1 | Ep-10 F1 | Ep-25 F1 (Mean ± Seed SD) | Ep-25 Rig 95% CI vs SFT |
|---|---:|---:|---:|---:|---:|
| `SFT` (8-ep train-only ref) | 46.94% | 46.94% | 46.94% | 46.94% ± 1.45% | — |
| `Exact` (zero sampling var) | 46.94% | 46.60% | 48.38% | 45.79% ± 2.59% | `[-3.27, +2.01]` pp |
| `CovShrink-SN` (on-policy) | 46.94% | 45.99% | 47.68% | 47.30% ± 1.93% | `[-1.24, +3.16]` pp |
| `CE` (continued cross-entropy) | 46.94% | 46.35% | 47.92% | 47.77% ± 1.13% | `[+0.13, +1.99]` pp |
| `SoftMacroF1` (secondary) | 46.94% | 47.00% | **49.12%** | **48.20% ± 1.55%** | `[-0.18, +2.74]` pp |
| `PPO-CovShrink-SN` (secondary) | 46.94% | 47.23% | 47.81% | **48.08% ± 0.58%** | `[-0.29, +4.35]` pp |
| `PPO-SN-RLOO` / `PPO-RLOO` | 46.94% | 47.63% / 47.36% | 45.39% / 46.69% | 46.18% ± 2.00% / 46.62% ± 1.62% | `[-2.77, +1.37]` / `[-1.80, +1.47]` |

**Disciplined conclusion**: removing action-sampling variance alone (`Exact`) still exhibited late-stage decline after peaking at epoch 10 (`48.38% -> 45.79%`), showing that sampling variance alone cannot explain late optimization drift. Secondary arms (`SoftMacroF1`, `PPO-CovShrink-SN`) improved point estimates and seed stability, though their rig-cluster CIs still cross zero (`+0.5 pp` primary gate unmet).

## 4. Exact Autoregressive Neural Sequence-Gradient Oracles (`V6-1D`, `ix/v6/seq_oracle.py`)

Enumerating all exact trajectories in FP64 across **Model B** (GRU, `4,096` trajectories), **Model C** (2-layer causal Transformer, `4,096` trajectories), and **Model D** (variable-length EOS causal Transformer, `1,093` exact halted trajectories; `65,536` paired MC draws for $G > 2$):
- **Score martingale vs reward-weighted cross-token Gram**: across every model and seed, unweighted cross-token expectation satisfies $|\mathbb{E}[\sum_{t<u} S_t^\top S_u]| < 10^{-15}$, whereas reward-weighted cross-token interaction $\mathbb{E}[R\sum_{t<u} S_t^\top S_u]$ is nonzero (`+18.42%` of diagonal mass on Model D `gated_quality` seed 42; sign varies across initializations).
- **Predictable token baseline hierarchy** (Model D `gated_quality`, $G=2$, 3-seed mean): `Opt-Traj-Theta 5.760` -> `Opt-Pred-Token-Diag 5.350` -> `Opt-Pred-Token-Past 5.114` -> **`Opt-Pred-Token-Full 5.076`** (`-11.9%` vs trajectory optimum), directly isolating both past and future cross-token variance contributions.
- **Exact EOS length-bias rotation**: on variable-length Model D (`gated_quality`), `Length-Norm-GRPO` rotates the exact expected update direction to **`cos = 0.914–0.919`** across $G \in \{2,4,8,16\}$, whereas `Unnorm-Dr.GRPO` and all detached LOO estimators preserve `cos = 1.00000`.
- **Sequence `Seq-CovShrink-SN`**: achieves the lowest variance among strictly unbiased estimators across $G \in \{2,4,8,16\}$ on Model D (`8.138, 3.682, 1.679, 0.788`), though online 20-step sequence SGD shows no universal superiority over `RLOO`/`GRPO` (`0.175` vs `0.188` vs `0.496` reward gain on Model D).

## 5. Mandatory Scope & Caveats
- `Gini-CovShrink-SN` bin boundaries were motivated by observing train-vs-dev entropy shift and must be treated as an **exploratory** development result (highest-Gini bin has `38-68` train samples vs `127-173` dev samples; original global guard at $G=16$ failed by `+8.71%`).
- All `V6-1B` variances are exact conditional per-prompt full-H1 trace risks before clipping, AdamW, KL, or PPO reuse; `cluster_test` remained 100% locked throughout v6.
