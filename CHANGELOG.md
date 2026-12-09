# Changelog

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
