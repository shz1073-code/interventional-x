"""SQLite-backed immutable evaluation run ledger for cross-version leaderboards and trends."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import time
from typing import Any


class RunConflictError(ValueError):
    """Raised when attempting to mutate or duplicate an already recorded immutable run_id."""


@dataclass(frozen=True)
class EvalRunRecord:
    run_id: str
    suite_name: str
    suite_sha256: str
    model_version: str
    git_sha: str
    dataset_asset_id: str
    metrics: dict[str, float]
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    total_tokens: int | None
    is_baseline: bool
    notes: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RunLedger:
    """Append-only SQLite ledger storing verified evaluation runs and baselines."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('''
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    suite_name TEXT NOT NULL,
                    suite_sha256 TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    git_sha TEXT NOT NULL,
                    dataset_asset_id TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    latency_p50_ms REAL,
                    latency_p95_ms REAL,
                    total_tokens INTEGER,
                    is_baseline INTEGER NOT NULL,
                    notes TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            ''')
            db.execute(
                'CREATE INDEX IF NOT EXISTS idx_runs_suite ON eval_runs (suite_name, created_at)'
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _row_to_record(self, row: sqlite3.Row) -> EvalRunRecord:
        return EvalRunRecord(
            run_id=row['run_id'],
            suite_name=row['suite_name'],
            suite_sha256=row['suite_sha256'],
            model_version=row['model_version'],
            git_sha=row['git_sha'],
            dataset_asset_id=row['dataset_asset_id'],
            metrics=json.loads(row['metrics_json']),
            latency_p50_ms=row['latency_p50_ms'],
            latency_p95_ms=row['latency_p95_ms'],
            total_tokens=row['total_tokens'],
            is_baseline=bool(row['is_baseline']),
            notes=row['notes'],
            created_at=float(row['created_at']),
        )

    def record_run(
        self,
        run_id: str,
        suite_name: str,
        suite_sha256: str,
        model_version: str,
        metrics: dict[str, float],
        *,
        git_sha: str = 'unknown',
        dataset_asset_id: str = '',
        latency_p50_ms: float | None = None,
        latency_p95_ms: float | None = None,
        total_tokens: int | None = None,
        is_baseline: bool = False,
        notes: str = '',
    ) -> EvalRunRecord:
        if not run_id or not suite_name or not suite_sha256 or not metrics:
            raise ValueError('invalid_run_metadata')
        clean_metrics = {str(k): float(v) for k, v in metrics.items()}
        now = time.time()
        with self._connect() as db:
            existing = db.execute(
                'SELECT run_id FROM eval_runs WHERE run_id = ?', (run_id,)
            ).fetchone()
            if existing is not None:
                raise RunConflictError(f'immutable_run_already_exists:{run_id}')
            if is_baseline:
                db.execute(
                    'UPDATE eval_runs SET is_baseline = 0 WHERE suite_name = ?', (suite_name,)
                )
            db.execute(
                '''INSERT INTO eval_runs
                   (run_id, suite_name, suite_sha256, model_version, git_sha, dataset_asset_id,
                    metrics_json, latency_p50_ms, latency_p95_ms, total_tokens, is_baseline,
                    notes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (
                    run_id, suite_name, suite_sha256, model_version, git_sha, dataset_asset_id,
                    json.dumps(clean_metrics, sort_keys=True), latency_p50_ms, latency_p95_ms,
                    total_tokens, int(is_baseline), notes, now,
                ),
            )
        return self.get(run_id)

    def get(self, run_id: str) -> EvalRunRecord:
        with self._connect() as db:
            row = db.execute('SELECT * FROM eval_runs WHERE run_id = ?', (run_id,)).fetchone()
        if row is None:
            raise KeyError(f'run_not_found:{run_id}')
        return self._row_to_record(row)

    def list_runs(self, suite_name: str | None = None) -> list[EvalRunRecord]:
        with self._connect() as db:
            if suite_name is None:
                rows = db.execute('SELECT * FROM eval_runs ORDER BY created_at, run_id').fetchall()
            else:
                rows = db.execute(
                    'SELECT * FROM eval_runs WHERE suite_name = ? ORDER BY created_at, run_id',
                    (suite_name,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def baseline_for(self, suite_name: str) -> EvalRunRecord | None:
        with self._connect() as db:
            row = db.execute(
                'SELECT * FROM eval_runs WHERE suite_name = ? AND is_baseline = 1 LIMIT 1',
                (suite_name,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def leaderboard(
        self,
        suite_name: str,
        metric_key: str,
        descending: bool = True,
    ) -> list[EvalRunRecord]:
        runs = [r for r in self.list_runs(suite_name) if metric_key in r.metrics]
        return sorted(
            runs,
            key=lambda r: r.metrics[metric_key],
            reverse=descending,
        )

    def suites(self) -> list[str]:
        with self._connect() as db:
            rows = db.execute(
                'SELECT DISTINCT suite_name FROM eval_runs ORDER BY suite_name'
            ).fetchall()
        return [str(r['suite_name']) for r in rows]
