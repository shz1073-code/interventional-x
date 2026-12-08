"""Append-only, optimistic SQLite turn events with immutable session/case bindings."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from collections.abc import Iterator
import json
from pathlib import Path
import sqlite3
import time
from typing import Any
import uuid


class StateConflict(ValueError):
    status_code = 409


@dataclass(frozen=True)
class TurnEvent:
    session_id: str
    case_id: str
    turn_id: str
    revision: int
    stage: str
    state: str
    payload_json: dict[str, Any]
    created_at: float


class TurnState:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS sessions(
                    session_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS events(
                    session_id TEXT NOT NULL, case_id TEXT NOT NULL, turn_id TEXT NOT NULL,
                    revision INTEGER NOT NULL, stage TEXT NOT NULL, state TEXT NOT NULL,
                    payload_json TEXT NOT NULL, created_at REAL NOT NULL,
                    PRIMARY KEY(turn_id,revision));
                CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
                    BEGIN SELECT RAISE(ABORT, 'append_only'); END;
                CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
                    BEGIN SELECT RAISE(ABORT, 'append_only'); END;
                CREATE TRIGGER IF NOT EXISTS sessions_no_update BEFORE UPDATE ON sessions
                    BEGIN SELECT RAISE(ABORT, 'immutable_case_binding'); END;
                CREATE TRIGGER IF NOT EXISTS sessions_no_delete BEFORE DELETE ON sessions
                    BEGIN SELECT RAISE(ABORT, 'immutable_case_binding'); END;
            ''')

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create_session(self, case_id: str) -> dict[str, str]:
        if type(case_id) is not str or not case_id or len(case_id) > 128:
            raise ValueError('invalid_case_id')
        session = uuid.uuid4().hex
        with self.connect() as db:
            db.execute('INSERT INTO sessions VALUES(?,?,?)', (session, case_id, time.time()))
        return {'session_id': session, 'case_id': case_id}

    def bind(self, session_id: str, case_id: str) -> None:
        with self.connect() as db:
            row = db.execute('SELECT case_id FROM sessions WHERE session_id=?',
                             (session_id,)).fetchone()
        if row is None or row['case_id'] != case_id:
            raise StateConflict('session_case_mismatch')

    def events(self, turn_id: str, after: int = 0) -> list[TurnEvent]:
        with self.connect() as db:
            rows = db.execute('SELECT * FROM events WHERE turn_id=? AND revision>? '
                              'ORDER BY revision', (turn_id, after)).fetchall()
        return [TurnEvent(**{**dict(row), 'payload_json': json.loads(row['payload_json'])})
                for row in rows]

    def append(self, session_id: str, case_id: str, turn_id: str, expected_revision: int,
               stage: str, state: str, payload: dict[str, Any]) -> TurnEvent:
        if (type(turn_id) is not str or not turn_id or len(turn_id) > 128 or
                type(expected_revision) is not int or expected_revision < 0):
            raise ValueError('invalid_turn_identity')
        if (state not in ('running', 'completed', 'failed', 'interrupted') or
                type(payload) is not dict):
            raise ValueError('invalid_turn_state')
        self.bind(session_id, case_id)
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            last = db.execute('SELECT * FROM events WHERE turn_id=? '
                              'ORDER BY revision DESC LIMIT 1', (turn_id,)).fetchone()
            if last and (last['session_id'] != session_id or last['case_id'] != case_id):
                raise StateConflict('turn_case_mismatch')
            if (last['revision'] if last else 0) != expected_revision:
                raise StateConflict('revision_conflict')
            if last and last['state'] in ('completed', 'interrupted', 'failed'):
                raise StateConflict('terminal_turn_is_immutable')
            event = TurnEvent(session_id, case_id, turn_id, expected_revision + 1,
                              stage, state, payload, time.time())
            db.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,?)',
                       (session_id, case_id, turn_id, event.revision, stage, state,
                        encoded, event.created_at))
        return event

    def recover_incomplete(self) -> list[str]:
        with self.connect() as db:
            rows = db.execute('SELECT e.* FROM events e WHERE revision='
                              '(SELECT MAX(revision) FROM events x WHERE x.turn_id=e.turn_id) '
                              "AND state NOT IN ('completed','interrupted','failed')").fetchall()
        recovered = []
        for row in rows:
            try:
                self.append(row['session_id'], row['case_id'], row['turn_id'], row['revision'],
                            'recovery', 'interrupted', {'reason': 'process_interrupted',
                            'resume_policy': 'replay evidence, new turn required for re-execution'})
                recovered.append(row['turn_id'])
            except StateConflict:
                continue
        return recovered

    def history(self, session_id: str, case_id: str, limit: int = 4) -> list[dict[str, Any]]:
        self.bind(session_id, case_id)
        with self.connect() as db:
            rows = db.execute("SELECT payload_json FROM events WHERE session_id=? AND case_id=? "
                              "AND state='completed' ORDER BY created_at DESC LIMIT ?",
                              (session_id, case_id, limit)).fetchall()
        result = []
        for row in reversed(rows):
            payload = json.loads(row['payload_json'])
            result.append({key: payload.get(key) for key in
                           ('case_id', 'turn_id', 'question', 'answer')})
        return result
