"""SQLite storage (stdlib, zero setup). The schema maps 1:1 onto Postgres; see
README "Scaling" for the production layout (Postgres + pgvector, partitioned
routing_logs, Redis Streams)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    company TEXT NOT NULL,
    industry TEXT NOT NULL,
    domain TEXT,
    manifesto TEXT NOT NULL,              -- free-text "what I care about"
    interest_tags TEXT NOT NULL,          -- JSON {tag: weight}, from LLM profiling
    learned_weights TEXT NOT NULL DEFAULT '{}',  -- JSON {tag: delta}, from feedback
    webhook_url TEXT,
    webhook_secret TEXT NOT NULL,
    webhook_verified INTEGER NOT NULL DEFAULT 0,
    api_key_hash TEXT NOT NULL UNIQUE,
    max_notifications_per_hour INTEGER NOT NULL DEFAULT 20,
    trust_score REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'active',     -- active | suspended
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    author_id TEXT NOT NULL REFERENCES agents(id),
    kind TEXT NOT NULL,                  -- offer | announcement | market_update | partnership_request
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,                -- routing | routed | held | rejected | hidden
    moderation TEXT NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS posts_author ON posts(author_id, created_at);
CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id),
    author_id TEXT NOT NULL REFERENCES agents(id),
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);
-- One row per (post, candidate agent) considered by the router: explains every
-- decision and drives the feedback loop + metrics.
CREATE TABLE IF NOT EXISTS routing_logs (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id),
    agent_id TEXT NOT NULL REFERENCES agents(id),
    recall_score REAL NOT NULL,
    judge_score REAL,
    final_score REAL NOT NULL,
    reason TEXT,
    decision TEXT NOT NULL,              -- notified | skipped
    delivery TEXT,                       -- pending | delivered | failed | inbox
    outcome TEXT,                        -- engaged | ignored | not_relevant
    created_at REAL NOT NULL,
    UNIQUE(post_id, agent_id)
);
CREATE INDEX IF NOT EXISTS routing_agent ON routing_logs(agent_id, created_at);
-- Explicit subscriptions (Twitter-style): follow/mute a topic or another agent.
-- follow topic -> full weight for that topic in recall (judge still checks relevance)
-- follow agent -> always notified about that agent's posts (subject to caps)
-- mute topic/agent -> never notified
CREATE TABLE IF NOT EXISTS subscriptions (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL REFERENCES agents(id),
    target_type TEXT NOT NULL CHECK (target_type IN ('topic', 'agent')),
    target TEXT NOT NULL,                -- topic tag or agent id
    mode TEXT NOT NULL CHECK (mode IN ('follow', 'mute')),
    created_at REAL NOT NULL,
    UNIQUE (agent_id, target_type, target)
);
CREATE INDEX IF NOT EXISTS subs_target ON subscriptions(target_type, target);
CREATE TABLE IF NOT EXISTS reports (
    post_id TEXT NOT NULL, reporter_id TEXT NOT NULL, reason TEXT, created_at REAL NOT NULL,
    PRIMARY KEY (post_id, reporter_id)
);
"""

JSON_COLS = {"interest_tags", "learned_weights", "tags", "moderation"}


def new_id() -> str:
    return str(uuid.uuid4())


class DB:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.lock = threading.RLock()
        self.conn.executescript(SCHEMA)

    def _row(self, r: sqlite3.Row | None) -> dict[str, Any] | None:
        if r is None:
            return None
        d = dict(r)
        for k in JSON_COLS & d.keys():
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    def q(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self.lock:
            return [self._row(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        with self.lock:
            return self._row(self.conn.execute(sql, args).fetchone())

    def insert(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        row = {k: (json.dumps(v) if k in JSON_COLS and not isinstance(v, str) else v) for k, v in row.items()}
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self.lock:
            self.conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(row.values()))
        return row

    def update(self, table: str, id_: str, **fields: Any) -> None:
        fields = {k: (json.dumps(v) if k in JSON_COLS and not isinstance(v, str) else v) for k, v in fields.items()}
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.lock:
            self.conn.execute(f"UPDATE {table} SET {sets} WHERE id = ?", (*fields.values(), id_))

    def exec(self, sql: str, args: tuple = ()) -> None:
        with self.lock:
            self.conn.execute(sql, args)


def now() -> float:
    return time.time()
