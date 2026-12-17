"""PostgreSQL 状态机（默认 SQLite 本地模式，SQL 同一套）。

派发靠 `UPDATE ... WHERE id=(SELECT ... LIMIT 1) RETURNING *`：
- PG 加 FOR UPDATE SKIP LOCKED，多 worker 不会抢同一行；
- SQLite 写入本身串行，等价于一次原子领取。
重试安全靠 UNIQUE(task_id, stage, input_key) + attempts，而不是靠消息队列的 ack。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_SQLITE = [
    """CREATE TABLE IF NOT EXISTS tasks(
        id TEXT PRIMARY KEY, source_key TEXT NOT NULL, params TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'queued', result_key TEXT, version INTEGER NOT NULL DEFAULT 0,
        error TEXT, created_at TEXT, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS stage_runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, stage TEXT NOT NULL,
        input_key TEXT NOT NULL, deps TEXT NOT NULL DEFAULT '{}', output_key TEXT,
        status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, err TEXT,
        created_at TEXT, started_at TEXT, ended_at TEXT,
        UNIQUE(task_id, stage, input_key))""",
    """CREATE TABLE IF NOT EXISTS artifacts(
        key TEXT PRIMARY KEY, task_id TEXT, stage TEXT, uri TEXT, meta TEXT, created_at TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_runs_queue ON stage_runs(status, stage, id)",
]

SCHEMA_PG = [
    """CREATE TABLE IF NOT EXISTS tasks(
        id TEXT PRIMARY KEY, source_key TEXT NOT NULL, params TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'queued', result_key TEXT, version INTEGER NOT NULL DEFAULT 0,
        error TEXT, created_at TEXT, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS stage_runs(
        id BIGSERIAL PRIMARY KEY, task_id TEXT NOT NULL, stage TEXT NOT NULL,
        input_key TEXT NOT NULL, deps TEXT NOT NULL DEFAULT '{}', output_key TEXT,
        status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, err TEXT,
        created_at TEXT, started_at TEXT, ended_at TEXT,
        UNIQUE(task_id, stage, input_key))""",
    """CREATE TABLE IF NOT EXISTS artifacts(
        key TEXT PRIMARY KEY, task_id TEXT, stage TEXT, uri TEXT, meta TEXT, created_at TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_runs_queue ON stage_runs(status, stage, id)",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DB:
    def __init__(self, url: str):
        self.url = url
        self.is_pg = url.startswith("postgres")
        self._lock = threading.Lock()
        if self.is_pg:
            import psycopg  # 可选依赖，只有生产环境才装

            self.conn = psycopg.connect(url, autocommit=True)
            self.conn.execute("SET lock_timeout = '5s'")
        else:
            path = Path(url.split("sqlite:///", 1)[-1])
            path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=10)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.execute("PRAGMA synchronous=NORMAL")
        self.init()

    # ---------- 基础 ----------
    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_pg else sql

    def q(self, sql: str, params: tuple = (), fetch: str | None = None):
        with self._lock:
            cur = self.conn.cursor()
            cur.execute(self._sql(sql), params)
            if fetch == "one":
                row = cur.fetchone()
                return self._dict(cur, row)
            if fetch == "all":
                return [self._dict(cur, r) for r in cur.fetchall()]
            return None

    @staticmethod
    def _dict(cur, row):
        if row is None:
            return None
        cols = [d[0] for d in cur.description]
        return dict(zip(cols, row))

    def init(self) -> None:
        for stmt in (SCHEMA_PG if self.is_pg else SCHEMA_SQLITE):
            self.q(stmt)

    # ---------- task ----------
    def create_task(self, task_id: str, source_key: str, params: dict) -> dict:
        ts = now()
        self.q(
            "INSERT INTO tasks(id, source_key, params, state, created_at, updated_at) VALUES(?,?,?,?,?,?)",
            (task_id, source_key, json.dumps(params, ensure_ascii=False), "queued", ts, ts),
        )
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> dict | None:
        row = self.q("SELECT * FROM tasks WHERE id=?", (task_id,), fetch="one")
        if row:
            row["params"] = json.loads(row["params"])
        return row

    def update_task(self, task_id: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.q(f"UPDATE tasks SET {cols}, updated_at=? WHERE id=?", (*fields.values(), now(), task_id))

    # ---------- stage runs ----------
    def enqueue(self, task_id: str, stage: str, input_key: str, deps: dict[str, str]) -> None:
        self.q(
            "INSERT INTO stage_runs(task_id, stage, input_key, deps, status, created_at) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(task_id, stage, input_key) DO NOTHING",
            (task_id, stage, input_key, json.dumps(deps, sort_keys=True), "queued", now()),
        )

    def mark_done_direct(self, task_id: str, stage: str, input_key: str, deps: dict[str, str], output_key: str) -> None:
        """跨任务缓存命中：不执行推理，直接落一条 done。"""
        self.q(
            "INSERT INTO stage_runs(task_id, stage, input_key, deps, status, output_key, created_at, ended_at) "
            "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(task_id, stage, input_key) DO NOTHING",
            (task_id, stage, input_key, json.dumps(deps, sort_keys=True), "done", output_key, now(), now()),
        )

    def claim(self, stage: str) -> dict | None:
        lock = " FOR UPDATE SKIP LOCKED" if self.is_pg else ""
        sql = (
            "UPDATE stage_runs SET status='running', attempts=attempts+1, started_at=? "
            "WHERE id=(SELECT id FROM stage_runs WHERE status='queued' AND stage=? ORDER BY id LIMIT 1" + lock + ") "
            "RETURNING *"
        )
        with self._lock:
            cur = self.conn.cursor()
            cur.execute(self._sql(sql), (now(), stage))
            return self._dict(cur, cur.fetchone())

    def claim_one(self, run_id: int) -> dict | None:
        sql = ("UPDATE stage_runs SET status='running', attempts=attempts+1, started_at=? "
               "WHERE id=? AND status='queued' RETURNING *")
        with self._lock:
            cur = self.conn.cursor()
            cur.execute(self._sql(sql), (now(), run_id))
            return self._dict(cur, cur.fetchone())

    def complete(self, run_id: int, output_key: str) -> None:
        self.q("UPDATE stage_runs SET status='done', output_key=?, ended_at=?, err=NULL WHERE id=?",
               (output_key, now(), run_id))

    def fail(self, run_id: int, err: str, max_attempts: int = 3) -> str:
        row = self.q("SELECT attempts FROM stage_runs WHERE id=?", (run_id,), fetch="one")
        attempts = int(row["attempts"]) if row else max_attempts
        status = "queued" if attempts < max_attempts else "dead"
        self.q("UPDATE stage_runs SET status=?, err=?, ended_at=? WHERE id=?", (status, err[:800], now(), run_id))
        return status

    def run_by_id(self, run_id: int) -> dict | None:
        return self.q("SELECT * FROM stage_runs WHERE id=?", (run_id,), fetch="one")

    def has_run(self, task_id: str, stage: str, input_key: str) -> dict | None:
        return self.q("SELECT * FROM stage_runs WHERE task_id=? AND stage=? AND input_key=?",
                      (task_id, stage, input_key), fetch="one")

    def latest_done(self, task_id: str, stage: str) -> dict | None:
        return self.q(
            "SELECT * FROM stage_runs WHERE task_id=? AND stage=? AND status='done' ORDER BY id DESC LIMIT 1",
            (task_id, stage), fetch="one")

    def runs(self, task_id: str) -> list[dict]:
        return self.q("SELECT * FROM stage_runs WHERE task_id=? ORDER BY id", (task_id,), fetch="all")

    # ---------- artifacts ----------
    def add_artifact(self, key: str, task_id: str, stage: str, uri: str, meta: dict) -> None:
        self.q(
            "INSERT INTO artifacts(key, task_id, stage, uri, meta, created_at) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET meta=excluded.meta",
            (key, task_id, stage, uri, json.dumps(meta, ensure_ascii=False), now()),
        )

    def get_artifact(self, key: str) -> dict | None:
        return self.q("SELECT * FROM artifacts WHERE key=?", (key,), fetch="one")

    def stats(self) -> dict:
        return {
            "tasks": (self.q("SELECT COUNT(*) c FROM tasks", fetch="one") or {}).get("c", 0),
            "runs": (self.q("SELECT COUNT(*) c FROM stage_runs", fetch="one") or {}).get("c", 0),
            "artifacts": (self.q("SELECT COUNT(*) c FROM artifacts", fetch="one") or {}).get("c", 0),
        }