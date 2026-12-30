# Changelog

## v8.0.0 (2026-12-29)
- **Production Hardening & Evidence-Aware Orchestration**:
  - Hardened `ix/config/validation.py` (`oneOf`, `anyOf`, `minimum`, `maximum` validation), `ix/obs/tracer.py` (ContextVar reset on serialization/I/O failures + portable non-POSIX fallback), `ix/data_platform/catalog.py` (thread-safe `BEGIN IMMEDIATE` + Mermaid label escaping), `ix/tools/executor.py` (structured retry + consistent circuit breaker accounting + context manager), and `ix/agent/orchestrator.py` (evidence-aware modality state tracking `ATTEMPTED` / `SUCCEEDED` / `EVIDENCE_VALIDATED`).
  - Accelerated `two_stage_excl` in `ix/vision/power_submodular_decoder.py` with bit-for-bit parity and hardened empty-grid / zero-intensity edge cases in `ix/vision/rational_interval_ops.py`.
- **Global Deduplication, Sync & Clean Packaging**:
  - Synced hardened `BadcaseFlywheel` (4-layer recursive ID firewall & atomic exports), SHA-256 evidence-verified `RunLedger`, fail-closed `ReleaseGate`, exact log-space `exact_mcnemar` in `ix/eval/statistics.py`, and hardened `ix/serve/vllm_worker.py` (chunked POST body limits, HTTP 400 on missing/corrupt images, dynamic `max_loras`, removed broken `audit_vllm_lora.AuditWorkerExtension` reference, zero module-global mutation).
  - Consolidated `ix/vision/submodular_decoder.py` as a clean thin wrapper delegating to `ix/vision/rational_interval_ops.py`.
  - Fixed `ix/__main__.py` to dispatch `ix.cli:main`, added PEP 561 `ix/py.typed`, slimmed root `README.md` (archiving full v4–v7 chronology to `docs/RESEARCH_LOG.md`), sanitized `scripts/check_release_hygiene.py`, and aligned CI with `pip install -e ".[dev]"` + CLI smoke checks.

## v7.0.0 (2026-12-27)
- Added V7-1 multilabel conditional Bayes survival & power-weighted submodular TAD (`ix/vision/power_submodular_decoder.py`), V7-2 exact 2.98M-param `Qwen3.5-4B` LoRA score Gram & unique-budget streaming `DR-GradInfluence`, and V7-3 single-factor `Qwen3.5-4B` causal drift dissection. See `docs/RESEARCH_LOG.md`.

## v6.0.0 (2026-12-26)
- Added Pillar 1 covariance-aware LOO shrinkage & autoregressive sequence oracles, Pillar 2 exact rational 3-threshold interval operators (`ix/vision/rational_interval_ops.py`), and Pillar 3 verifier-gradient alignment & 32-layer Qwen probe.

## v5.0.0 (2026-12-26)
- Added zero-hyperparameter Quality-Anchored Submodular Facility-Location TAD (`2.36x` locked `mAP@0.7`) and exact-oracle gated PG study (`SN-RLOO`).

## v4.1.0 – v4.5.0 (2026-12-08 – 2026-12-23)
- Initial release of Interventional-X, rig-invariant fusion (`48.81%` unseen-rig Macro-F1), ActionFormer-lite 1D detector, dual Data/Eval Platform, and standalone video verifier bypass.
