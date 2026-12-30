"""SQLite-backed dataset & feature asset catalog with SHA-256 immutability and lineage DAG."""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import time
from typing import Any


class AssetConflictError(ValueError):
    """Raised when attempting to overwrite a registered asset with a different SHA-256."""


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    kind: str
    sha256: str
    row_count: int
    frozen: bool
    parent_ids: tuple[str, ...]
    quality_summary: dict[str, Any]
    source_uri: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_rollback(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        conn.execute('ROLLBACK')


def _escape_mermaid_label(text: str) -> str:
    cleaned = text.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ')
    return cleaned.replace('"', '&quot;')


class DatasetCatalog:
    """Append-safe SQLite metadata & lineage catalog (storage backend swappable via interface)."""

    VALID_KINDS = (
        'raw_split', 'feature_store', 'eval_suite', 'flywheel_pool', 'model_artifact',
    )

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(self._connect()) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=NORMAL')
            try:
                db.execute('BEGIN IMMEDIATE')
                db.execute('''
                    CREATE TABLE IF NOT EXISTS assets (
                        asset_id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        row_count INTEGER NOT NULL,
                        frozen INTEGER NOT NULL,
                        parent_ids_json TEXT NOT NULL,
                        quality_summary_json TEXT NOT NULL,
                        source_uri TEXT NOT NULL,
                        created_at REAL NOT NULL
                    )
                ''')
                db.execute('''
                    CREATE TABLE IF NOT EXISTS lineage_edges (
                        parent_id TEXT NOT NULL,
                        child_id TEXT NOT NULL,
                        PRIMARY KEY (parent_id, child_id)
                    )
                ''')
                db.execute('COMMIT')
            except Exception:
                _safe_rollback(db)
                raise

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA busy_timeout=30000')
        return conn

    def _row_to_record(self, row: sqlite3.Row) -> AssetRecord:
        return AssetRecord(
            asset_id=row['asset_id'],
            kind=row['kind'],
            sha256=row['sha256'],
            row_count=int(row['row_count']),
            frozen=bool(row['frozen']),
            parent_ids=tuple(json.loads(row['parent_ids_json'])),
            quality_summary=json.loads(row['quality_summary_json']),
            source_uri=row['source_uri'],
            created_at=float(row['created_at']),
        )

    def register(
        self,
        asset_id: str,
        kind: str,
        sha256_digest: str,
        row_count: int,
        *,
        frozen: bool = False,
        parent_ids: tuple[str, ...] | list[str] = (),
        quality_summary: dict[str, Any] | None = None,
        source_uri: str = '',
    ) -> AssetRecord:
        """Register an immutable versioned asset; idempotent on matching SHA-256."""
        if kind not in self.VALID_KINDS:
            raise ValueError(f'invalid_asset_kind:{kind}')
        if not asset_id or not sha256_digest or row_count < 0:
            raise ValueError('invalid_asset_metadata')
        parents = tuple(dict.fromkeys(str(p) for p in parent_ids))
        if asset_id in parents:
            raise ValueError('self_referential_lineage')
        summary = quality_summary or {}
        now = time.time()

        with contextlib.closing(self._connect()) as db:
            try:
                db.execute('BEGIN IMMEDIATE')
                existing = db.execute(
                    'SELECT * FROM assets WHERE asset_id = ?', (asset_id,)
                ).fetchone()
                if existing is not None:
                    db.execute('COMMIT')
                    if existing['sha256'] != sha256_digest:
                        raise AssetConflictError(
                            f'asset_sha256_conflict:{asset_id}:'
                            f'{existing["sha256"][:12]}!={sha256_digest[:12]}'
                        )
                    return self._row_to_record(existing)
                for parent in parents:
                    p_row = db.execute(
                        'SELECT 1 FROM assets WHERE asset_id = ?', (parent,)
                    ).fetchone()
                    if p_row is None:
                        raise ValueError(f'unknown_parent_asset:{parent}')
                db.execute(
                    '''INSERT INTO assets
                       (asset_id, kind, sha256, row_count, frozen, parent_ids_json,
                        quality_summary_json, source_uri, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    (
                        asset_id, kind, sha256_digest, int(row_count), int(frozen),
                        json.dumps(list(parents)), json.dumps(summary, ensure_ascii=False),
                        source_uri, now,
                    ),
                )
                for parent in parents:
                    db.execute(
                        'INSERT OR IGNORE INTO lineage_edges (parent_id, child_id) VALUES (?, ?)',
                        (parent, asset_id),
                    )
                row = db.execute(
                    'SELECT * FROM assets WHERE asset_id = ?', (asset_id,)
                ).fetchone()
                db.execute('COMMIT')
                return self._row_to_record(row)
            except Exception:
                _safe_rollback(db)
                raise

    def get(self, asset_id: str) -> AssetRecord:
        with contextlib.closing(self._connect()) as db:
            row = db.execute('SELECT * FROM assets WHERE asset_id = ?', (asset_id,)).fetchone()
        if row is None:
            raise KeyError(f'asset_not_found:{asset_id}')
        return self._row_to_record(row)

    def list_assets(self, kind: str | None = None) -> list[AssetRecord]:
        with contextlib.closing(self._connect()) as db:
            if kind is None:
                rows = db.execute('SELECT * FROM assets ORDER BY created_at, asset_id').fetchall()
            else:
                rows = db.execute(
                    'SELECT * FROM assets WHERE kind = ? ORDER BY created_at, asset_id', (kind,)
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def lineage_ancestors(self, asset_id: str) -> list[str]:
        """Return deterministic topological list of upstream ancestor asset IDs."""
        self.get(asset_id)
        visited: set[str] = set()
        order: list[str] = []
        with contextlib.closing(self._connect()) as db:
            def dfs(node: str) -> None:
                parents = [
                    r['parent_id'] for r in db.execute(
                        'SELECT parent_id FROM lineage_edges WHERE child_id = ? '
                        'ORDER BY parent_id', (node,)
                    ).fetchall()
                ]
                for parent in parents:
                    if parent not in visited:
                        visited.add(parent)
                        dfs(parent)
                        order.append(parent)
            dfs(asset_id)
        return order

    def lineage_descendants(self, asset_id: str) -> list[str]:
        """Return deterministic list of downstream dependent asset IDs."""
        self.get(asset_id)
        visited: set[str] = set()
        order: list[str] = []
        with contextlib.closing(self._connect()) as db:
            def dfs(node: str) -> None:
                children = [
                    r['child_id'] for r in db.execute(
                        'SELECT child_id FROM lineage_edges WHERE parent_id = ? '
                        'ORDER BY child_id', (node,)
                    ).fetchall()
                ]
                for child in children:
                    if child not in visited:
                        visited.add(child)
                        order.append(child)
                        dfs(child)
            dfs(asset_id)
        return order

    def export_mermaid_dag(self) -> str:
        """Render the complete asset lineage graph as Mermaid flowchart syntax."""
        assets = self.list_assets()
        lines = ['flowchart LR']
        for idx, asset in enumerate(assets):
            tag = ' [FROZEN]' if asset.frozen else ''
            safe_id = _escape_mermaid_label(asset.asset_id)
            safe_kind = _escape_mermaid_label(asset.kind)
            lines.append(
                f'  n{idx}["{safe_id} ({safe_kind}, n={asset.row_count}){tag}"]'
            )
        id_to_node = {a.asset_id: f'n{i}' for i, a in enumerate(assets)}
        with contextlib.closing(self._connect()) as db:
            edges = db.execute(
                'SELECT parent_id, child_id FROM lineage_edges ORDER BY parent_id, child_id'
            ).fetchall()
        for edge in edges:
            src = id_to_node.get(edge['parent_id'])
            dst = id_to_node.get(edge['child_id'])
            if src and dst:
                lines.append(f'  {src} --> {dst}')
        return '\n'.join(lines)
