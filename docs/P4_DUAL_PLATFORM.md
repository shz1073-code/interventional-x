# Phase 4: Enterprise Lightweight Data Platform & Evaluation Platform

## 1. Design Philosophy: Swappable Storage, Immutable Contracts

Instead of adding heavyweight single-node distributed middleware (Kafka, Airflow, K8s), Phase 4 implements the exact **durable data and evaluation platform contracts** used in production ML organizations on top of WAL-mode SQLite, JSONL, and SHA-256 verification — keeping 100% of the platform pure-CPU testable in CI while allowing storage adapters to be swapped without changing upstream contracts.

## 2. Data Platform (`ix/data_platform/`)

- **`DatasetCatalog` (`catalog.py`)**: SQLite-backed asset and lineage registry storing versioned `raw_split`, `feature_store`, `eval_suite`, `flywheel_pool`, and `model_artifact` records with SHA-256 immutability (`AssetConflictError` on silent hash overwrite), frozen benchmark locks, ancestor/descendant lineage DAG traversal, and Mermaid DAG export.
- **`BadcaseFlywheel` (`flywheel.py`)**: Automated failure ingestion pipeline with a **hard frozen-test contamination firewall** (matching `frozen_sample_ids`, `frozen_video_ids`, and normalized `frozen_questions`). Contaminated items are strictly routed to `quarantined_eval_badcases.jsonl` and never enter `sft_dpo_review_pool.jsonl`.

## 3. Evaluation Platform (`ix/eval_platform/`)

- **`RunLedger` (`ledger.py`)**: Append-only SQLite experiment ledger tracking `run_id`, `suite_name`, `suite_sha256`, `model_version`, `git_sha`, `dataset_asset_id`, metrics, latency, tokens, and baseline markers (`RunConflictError` on duplicate `run_id`).
- **`ReleaseGate` (`release_gate.py`)**: Declarative policy engine enforcing `suite_sha256` parity, absolute metric floors/ceilings, maximum allowed regressions vs. locked baseline, improvement requirements, and statistical significance (`max_p_value`), outputting structured `PASS` / `BLOCK` decisions and Markdown approval tables.
- **`DualPlatformPortal` (`portal.py`)**: Zero-backend, XSS-escaped 4-tab static HTML portal unifying Data Catalog & Lineage DAG, Eval Run Leaderboard, Release Gate Audits, and Badcase Flywheel triage.

## 4. Real P0–P3 Bootstrap Verification (`outputs/v4_p4/`)

Populated directly from verified `enterprise-v4` P0–P3 artifacts via `python -m ix.eval_platform.bootstrap_real`:
- **8 versioned assets** registered with verified SHA-256 lineage edges (`cathaction_source_audit@v1` -> `rig_cluster_split@v1` -> `features_full_video_stride8@v1`, `agent_golden_v3_test@frozen`, `badcase_flywheel_pool@20261209`).
- **12 immutable evaluation runs** across 5 suites (`visual_action_cluster_test_871`, `temporal_det_cluster_test_44v`, `agent_golden_v3_test`, `safety_redteam_v1`, `vllm_serving_drift_2x2`).
- **6 real Release Gate audits**: **4 PASS** (`P3-a 48.81%`, `P3-b ActionFormer-lite 24.09%/10.35%`, `P1-c Redteam 0% unsafe miss`, `P1-c Golden 96.88% natural delivery`) and **2 BLOCK** (`P2-b heuristic boundary refiner` blocked for `mAP@0.5` regression; `vLLM prefix_caching=True` blocked for `-75 pp` motion drift).
