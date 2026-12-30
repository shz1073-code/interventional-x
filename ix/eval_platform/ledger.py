"""SQLite-backed immutable evaluation run ledger with SHA-256 verified metric provenance."""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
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
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_rollback(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        conn.execute('ROLLBACK')


def _extract_json_path(payload: Any, keys: tuple[str, ...] | list[str]) -> float:
    cur = payload
    for key in keys:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            raise KeyError('.'.join(keys))
    val = float(cur)
    if not math.isfinite(val):
        raise ValueError(f'non_finite_evidence_value:{".".join(keys)}')
    return val


def _resolve_metric_paths(
    payload: Any,
    metrics: dict[str, float],
    metric_paths: dict[str, tuple[str, ...]] | None,
) -> dict[str, list[str]]:
    resolved: dict[str, list[str]] = {}
    for name, expected in metrics.items():
        if not math.isfinite(expected):
            raise ValueError(f'non_finite_metric:{name}')
        if metric_paths is not None:
            if name not in metric_paths:
                raise ValueError(f'evidence_metric_path_missing:{name}')
            path = tuple(metric_paths[name])
            actual = _extract_json_path(payload, path)
        elif isinstance(payload, dict) and name in payload:
            path = (name,)
            actual = float(payload[name])
        elif (
            isinstance(payload, dict)
            and isinstance(payload.get('metrics'), dict)
            and name in payload['metrics']
        ):
            path = ('metrics', name)
            actual = float(payload['metrics'][name])
        else:
            raise ValueError(f'evidence_metric_not_found:{name}')
        if not math.isfinite(actual):
            raise ValueError(f'non_finite_evidence_metric:{name}')
        if abs(actual - expected) > 1e-9:
            raise ValueError(f'evidence_metric_mismatch:{name}:{actual}!={expected}')
        resolved[name] = list(path)
    return resolved


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


class RunLedger:
    """Append-only SQLite ledger storing verified evaluation runs and baselines."""

    def __init__(self, path: Path, *, evidence_root: Path | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.evidence_root = Path(evidence_root) if evidence_root is not None else None
        with contextlib.closing(self._connect()) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=NORMAL')
            try:
                db.execute('BEGIN IMMEDIATE')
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
                        created_at REAL NOT NULL,
                        evidence_json TEXT NOT NULL DEFAULT '{}'
                    )
                ''')
                cols = {
                    str(r['name']) for r in db.execute('PRAGMA table_info(eval_runs)').fetchall()
                }
                if 'evidence_json' not in cols:
                    db.execute(
                        "ALTER TABLE eval_runs ADD COLUMN evidence_json TEXT NOT NULL DEFAULT '{}'"
                    )
                db.execute(
                    'CREATE INDEX IF NOT EXISTS idx_runs_suite '
                    'ON eval_runs (suite_name, created_at)'
                )
                db.execute('COMMIT')
            except Exception:
                _safe_rollback(db)
                raise

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA busy_timeout=30000')
        return conn

    def _row_to_record(self, row: sqlite3.Row) -> EvalRunRecord:
        ev_raw = row['evidence_json'] if 'evidence_json' in row.keys() else '{}'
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
            evidence=json.loads(ev_raw or '{}'),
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
        source_path: Path | None = None,
        metric_paths: dict[str, tuple[str, ...]] | None = None,
    ) -> EvalRunRecord:
        if not run_id or not suite_name or not suite_sha256 or not metrics:
            raise ValueError('invalid_run_metadata')
        clean_metrics: dict[str, float] = {}
        for k, v in metrics.items():
            val = float(v)
            if not math.isfinite(val):
                raise ValueError(f'non_finite_metric:{k}')
            clean_metrics[str(k)] = val
        if latency_p50_ms is not None and not math.isfinite(float(latency_p50_ms)):
            raise ValueError('non_finite_latency_p50_ms')
        if latency_p95_ms is not None and not math.isfinite(float(latency_p95_ms)):
            raise ValueError('non_finite_latency_p95_ms')
        evidence: dict[str, Any] = {}
        if source_path is not None:
            src = Path(source_path).resolve()
            if not src.exists():
                raise FileNotFoundError(f'evidence_source_missing:{src}')
            digest = _sha256_file(src)
            payload = json.loads(src.read_text(encoding='utf-8'))
            resolved_paths = _resolve_metric_paths(payload, clean_metrics, metric_paths)
            evidence = {
                'source_path': str(src),
                'source_sha256': digest,
                'metric_paths': resolved_paths,
                'verified_at_record': True,
            }
            rel_base = self.evidence_root or self.path.parent
            if _is_within(src, rel_base):
                evidence['source_relpath'] = str(src.relative_to(rel_base.resolve()))
        metrics_json = json.dumps(clean_metrics, sort_keys=True, allow_nan=False)
        evidence_json = json.dumps(evidence, sort_keys=True, allow_nan=False)
        now = time.time()
        with contextlib.closing(self._connect()) as db:
            try:
                db.execute('BEGIN IMMEDIATE')
                existing = db.execute(
                    'SELECT run_id FROM eval_runs WHERE run_id = ?', (run_id,)
                ).fetchone()
                if existing is not None:
                    raise RunConflictError(f'immutable_run_already_exists:{run_id}')
                if is_baseline:
                    db.execute(
                        'UPDATE eval_runs SET is_baseline = 0 WHERE suite_name = ?',
                        (suite_name,),
                    )
                db.execute(
                    '''INSERT INTO eval_runs
                       (run_id, suite_name, suite_sha256, model_version, git_sha,
                        dataset_asset_id, metrics_json, latency_p50_ms, latency_p95_ms,
                        total_tokens, is_baseline, notes, created_at, evidence_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    (
                        run_id, suite_name, suite_sha256, model_version, git_sha,
                        dataset_asset_id, metrics_json, latency_p50_ms, latency_p95_ms,
                        total_tokens, int(is_baseline), notes, now, evidence_json,
                    ),
                )
                row = db.execute(
                    'SELECT * FROM eval_runs WHERE run_id = ?', (run_id,)
                ).fetchone()
                db.execute('COMMIT')
                return self._row_to_record(row)
            except Exception:
                _safe_rollback(db)
                raise

    def _resolve_evidence_path(
        self,
        ev: dict[str, Any],
        evidence_root: Path | None,
    ) -> Path | None:
        raw_src = Path(str(ev['source_path']))
        root = evidence_root if evidence_root is not None else self.evidence_root
        candidates: list[Path] = []
        if raw_src.is_absolute():
            candidates.append(raw_src)
        else:
            if root is not None:
                rel_cand = Path(root) / raw_src
                if _is_within(rel_cand, Path(root)):
                    candidates.append(rel_cand)
            ledger_rel = self.path.parent / raw_src
            if _is_within(ledger_rel, self.path.parent):
                candidates.append(ledger_rel)
            candidates.append(raw_src)
        relpath = ev.get('source_relpath')
        if isinstance(relpath, str) and relpath:
            if root is not None:
                c = Path(root) / relpath
                if _is_within(c, Path(root)):
                    candidates.append(c)
            c2 = self.path.parent / relpath
            if _is_within(c2, self.path.parent):
                candidates.append(c2)
        if root is not None:
            by_name = Path(root) / raw_src.name
            if _is_within(by_name, Path(root)):
                candidates.append(by_name)
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def verify_evidence(
        self,
        run_id: str,
        evidence_root: Path | None = None,
    ) -> tuple[bool, str]:
        """Re-hash the recorded metric JSON artifact and verify every recorded metric matches."""
        rec = self.get(run_id)
        ev = rec.evidence
        if not ev or 'source_path' not in ev or 'source_sha256' not in ev:
            return False, 'no_evidence_recorded'
        src = self._resolve_evidence_path(ev, evidence_root)
        if src is None:
            return False, 'evidence_file_missing'
        if _sha256_file(src) != str(ev['source_sha256']):
            return False, 'evidence_sha256_tampered'
        try:
            payload = json.loads(src.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return False, 'evidence_json_invalid'
        paths = ev.get('metric_paths') or {}
        for metric_name, expected in rec.metrics.items():
            if not math.isfinite(float(expected)):
                return False, f'evidence_metric_non_finite:{metric_name}'
            key_path = paths.get(metric_name)
            if not key_path:
                return False, f'evidence_path_missing:{metric_name}'
            try:
                actual = _extract_json_path(payload, key_path)
            except (KeyError, TypeError, ValueError):
                return False, f'evidence_metric_missing:{metric_name}'
            if not math.isfinite(actual) or abs(actual - expected) > 1e-9:
                return False, f'evidence_metric_mismatch:{metric_name}'
        return True, 'ok'

    def get(self, run_id: str) -> EvalRunRecord:
        with contextlib.closing(self._connect()) as db:
            row = db.execute('SELECT * FROM eval_runs WHERE run_id = ?', (run_id,)).fetchone()
        if row is None:
            raise KeyError(f'run_not_found:{run_id}')
        return self._row_to_record(row)

    def list_runs(self, suite_name: str | None = None) -> list[EvalRunRecord]:
        with contextlib.closing(self._connect()) as db:
            if suite_name is None:
                rows = db.execute(
                    'SELECT * FROM eval_runs ORDER BY created_at, run_id'
                ).fetchall()
            else:
                rows = db.execute(
                    'SELECT * FROM eval_runs WHERE suite_name = ? ORDER BY created_at, run_id',
                    (suite_name,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def baseline_for(self, suite_name: str) -> EvalRunRecord | None:
        with contextlib.closing(self._connect()) as db:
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
        with contextlib.closing(self._connect()) as db:
            rows = db.execute(
                'SELECT DISTINCT suite_name FROM eval_runs ORDER BY suite_name'
            ).fetchall()
        return [str(r['suite_name']) for r in rows]
