"""存储：scores / gold_set / eval_runs / llm_calls。

幂等键唯一约束放在库层而不是应用层——应用层的"先查再插"在并发下会漏，
唯一索引是唯一的真保证。同键重复插入捕获 IntegrityError 后回读既有行。

`llm_calls` 是调用计数的账：3.1 的幂等验收要求"模型不被重复调用——以调用
计数验证"，没有这张表就只能信日志。

后端：``FD_SENTIMENT_PG_URI`` 已配置时走共享 PostgreSQL；未配置时回退 SQLite
（路径由 ``FD_SENTIMENT_DB`` 或构造参数给出）。两套后端表结构对齐，SQL 仅
占位符方言不同（见 ``db_core.session``）。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from . import db_core
from .models import BANDS as _ALL_BANDS

EVAL_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL UNIQUE,
    prompt_version  TEXT NOT NULL,
    model           TEXT NOT NULL,
    set_version     TEXT NOT NULL,
    samples         INTEGER NOT NULL,
    hits            INTEGER NOT NULL,
    -- 零样本（全部样本失败）时命中率不可计算，故允许 NULL
    hit_rate        REAL,
    calibration_ok  INTEGER NOT NULL,
    report_json     TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS scores (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id          TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    model           TEXT NOT NULL,
    score           REAL NOT NULL,
    band            TEXT NOT NULL,
    confidence      REAL NOT NULL,
    evidence_json   TEXT NOT NULL,
    as_of           TEXT NOT NULL,
    scored_at       TEXT NOT NULL,
    chunk_index     INTEGER,
    chunk_total     INTEGER,
    doc_type        TEXT,
    tier_check_json TEXT,
    UNIQUE (doc_id, content_hash, prompt_version, model)
);
CREATE INDEX IF NOT EXISTS idx_scores_doc     ON scores (doc_id, as_of);
CREATE INDEX IF NOT EXISTS idx_scores_asof    ON scores (as_of);
CREATE INDEX IF NOT EXISTS idx_scores_version ON scores (prompt_version, model);

CREATE TABLE IF NOT EXISTS gold_set (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    set_version    TEXT NOT NULL,
    doc_id         TEXT NOT NULL,
    as_of          TEXT NOT NULL,
    expected_band  TEXT NOT NULL,
    text           TEXT NOT NULL,
    note           TEXT,
    UNIQUE (set_version, doc_id)
);

""" + EVAL_RUNS_DDL + """
CREATE TABLE IF NOT EXISTS llm_calls (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id        TEXT,
    model         TEXT NOT NULL,
    purpose       TEXT NOT NULL,
    ok            INTEGER NOT NULL,
    latency_ms    INTEGER,
    error         TEXT,
    created_at    TEXT NOT NULL
);
"""

#: PostgreSQL 对齐 DDL（幂等；布尔列用 BOOLEAN，自增主键用 BIGSERIAL）。
SCHEMA_PG = """
CREATE TABLE IF NOT EXISTS scores (
    id              BIGSERIAL PRIMARY KEY,
    doc_id          TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    model           TEXT NOT NULL,
    score           DOUBLE PRECISION NOT NULL,
    band            TEXT NOT NULL,
    confidence      DOUBLE PRECISION NOT NULL,
    evidence_json   TEXT NOT NULL,
    as_of           TEXT NOT NULL,
    scored_at       TEXT NOT NULL,
    chunk_index     INTEGER,
    chunk_total     INTEGER,
    doc_type        TEXT,
    tier_check_json TEXT,
    UNIQUE (doc_id, content_hash, prompt_version, model)
);
CREATE INDEX IF NOT EXISTS idx_scores_doc     ON scores (doc_id, as_of);
CREATE INDEX IF NOT EXISTS idx_scores_asof    ON scores (as_of);
CREATE INDEX IF NOT EXISTS idx_scores_version ON scores (prompt_version, model);

CREATE TABLE IF NOT EXISTS gold_set (
    id             BIGSERIAL PRIMARY KEY,
    set_version    TEXT NOT NULL,
    doc_id         TEXT NOT NULL,
    as_of          TEXT NOT NULL,
    expected_band  TEXT NOT NULL,
    text           TEXT NOT NULL,
    note           TEXT,
    UNIQUE (set_version, doc_id)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id              BIGSERIAL PRIMARY KEY,
    run_id          TEXT NOT NULL UNIQUE,
    prompt_version  TEXT NOT NULL,
    model           TEXT NOT NULL,
    set_version     TEXT NOT NULL,
    samples         INTEGER NOT NULL,
    hits            INTEGER NOT NULL,
    hit_rate        DOUBLE PRECISION,
    calibration_ok  BOOLEAN NOT NULL,
    report_json     TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id            BIGSERIAL PRIMARY KEY,
    doc_id        TEXT,
    model         TEXT NOT NULL,
    purpose       TEXT NOT NULL,
    ok            BOOLEAN NOT NULL,
    latency_ms    INTEGER,
    error         TEXT,
    created_at    TEXT NOT NULL
);
"""


class Store:
    """线程安全的最小存储层。批量打分用线程池，故每次操作独立连接。"""

    #: 带 BIGSERIAL 主键的表（导入显式 id 后需把序列对齐到 MAX(id)）。
    _SERIAL_TABLES = ("scores", "gold_set", "eval_runs", "llm_calls")

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if db_core.use_pg():
            with db_core.session(self.db_path) as c:
                c.executescript(SCHEMA_PG)
                self._align_sequences(c)
            return

        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path, timeout=30, isolation_level=None) as c:
            c.row_factory = sqlite3.Row
            c.executescript(SCHEMA)
            # 老库迁移：strong_tier_check 是 v3 引入的列，已存在的库 ALTER 补上
            # （executescript 的 CREATE TABLE IF NOT EXISTS 不会改已建的表）
            cols = {r[1] for r in c.execute("PRAGMA table_info(scores)")}
            if "tier_check_json" not in cols:
                c.execute("ALTER TABLE scores ADD COLUMN tier_check_json TEXT")
            # 老库迁移：hit_rate 曾是 NOT NULL，零样本轮写不了 null。SQLite 不能
            # 改列约束，只能重建表（数据原样搬）。
            er_cols = {r[1]: r for r in c.execute("PRAGMA table_info(eval_runs)")}
            if er_cols.get("hit_rate") and er_cols["hit_rate"][3]:
                c.execute("ALTER TABLE eval_runs RENAME TO eval_runs_legacy")
                c.execute(EVAL_RUNS_DDL)
                c.execute(
                    """INSERT INTO eval_runs
                       (id, run_id, prompt_version, model, set_version, samples, hits,
                        hit_rate, calibration_ok, report_json, created_at)
                       SELECT id, run_id, prompt_version, model, set_version, samples, hits,
                              hit_rate, calibration_ok, report_json, created_at
                       FROM eval_runs_legacy"""
                )
                c.execute("DROP TABLE eval_runs_legacy")

    @staticmethod
    def _align_sequences(c: db_core.Conn) -> None:
        """把 BIGSERIAL 序列对齐到现有 MAX(id)，避免导入显式 id 后自增主键撞号。"""
        for table in Store._SERIAL_TABLES:
            c.execute(
                "SELECT setval(pg_get_serial_sequence(?, 'id'),"
                " COALESCE((SELECT MAX(id) FROM " + table + "), 1),"
                " (SELECT MAX(id) FROM " + table + ") IS NOT NULL)",
                (table,),
            )

    # ---- scores -------------------------------------------------------
    def get_score(self, doc_id: str, content_hash: str, prompt_version: str, model: str) -> dict[str, Any] | None:
        with db_core.session(self.db_path) as c:
            row = c.execute(
                "SELECT * FROM scores WHERE doc_id=? AND content_hash=? AND prompt_version=? AND model=?",
                (doc_id, content_hash, prompt_version, model),
            ).fetchone()
            return _row_to_score(row) if row else None

    def insert_score(self, rec: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """返回 (记录, created)。同键已存在时返回既有行且 created=False。"""
        sql = """INSERT INTO scores
                   (doc_id, content_hash, prompt_version, model, score, band, confidence,
                    evidence_json, as_of, scored_at, chunk_index, chunk_total, doc_type, tier_check_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""
        params = (
            rec["doc_id"], rec["content_hash"], rec["prompt_version"], rec["model"],
            rec["score"], rec["band"], rec["confidence"],
            json.dumps(rec["evidence_spans"], ensure_ascii=False),
            rec["as_of"], rec["scored_at"],
            rec.get("chunk_index"), rec.get("chunk_total"), rec.get("doc_type"),
            json.dumps(rec["strong_tier_check"], ensure_ascii=False) if rec.get("strong_tier_check") else None,
        )
        with self._lock, db_core.session(self.db_path) as c:
            try:
                if db_core.use_pg():
                    row = c.execute(sql + " RETURNING *", params).fetchone()
                else:
                    cur = c.execute(sql, params)
                    row = c.execute("SELECT * FROM scores WHERE id=?", (cur.lastrowid,)).fetchone()
                return _row_to_score(row), True
            except Exception as exc:
                if not db_core.is_integrity_error(exc):
                    raise
                # PG 唯一约束冲突会中止当前事务，需先回滚再回读既有行。
                c.rollback()
                row = c.execute(
                    "SELECT * FROM scores WHERE doc_id=? AND content_hash=? AND prompt_version=? AND model=?",
                    (rec["doc_id"], rec["content_hash"], rec["prompt_version"], rec["model"]),
                ).fetchone()
                return _row_to_score(row), False

    def list_scores(self, *, doc_id: str | None = None, prompt_version: str | None = None,
                    since: str | None = None, until: str | None = None,
                    limit: int = 200) -> list[dict[str, Any]]:
        sql = "SELECT * FROM scores WHERE 1=1"
        args: list[Any] = []
        if doc_id:
            sql += " AND doc_id=?"; args.append(doc_id)
        if prompt_version:
            sql += " AND prompt_version=?"; args.append(prompt_version)
        if since:
            sql += " AND as_of>=?"; args.append(since)
        if until:
            sql += " AND as_of<=?"; args.append(until)
        sql += " ORDER BY id DESC LIMIT ?"; args.append(limit)
        with db_core.session(self.db_path) as c:
            return [_row_to_score(r) for r in c.execute(sql, args).fetchall()]

    def has_scores(self, doc_id: str, prompt_version: str, model: str) -> bool:
        with db_core.session(self.db_path) as c:
            row = c.execute(
                "SELECT 1 FROM scores WHERE doc_id=? AND prompt_version=? AND model=? LIMIT 1",
                (doc_id, prompt_version, model),
            ).fetchone()
            return row is not None

    def score_count(self) -> int:
        with db_core.session(self.db_path) as c:
            return int(c.execute("SELECT COUNT(*) FROM scores").fetchone()[0])

    # ---- llm_calls ----------------------------------------------------
    def log_llm_call(self, *, doc_id: str | None, model: str, purpose: str,
                     ok: bool, latency_ms: int | None, error: str | None, created_at: str) -> None:
        with self._lock, db_core.session(self.db_path) as c:
            c.execute(
                "INSERT INTO llm_calls (doc_id, model, purpose, ok, latency_ms, error, created_at) VALUES (?,?,?,?,?,?,?)",
                (doc_id, model, purpose, bool(ok), latency_ms, error, created_at),
            )

    def llm_call_count(self) -> int:
        with db_core.session(self.db_path) as c:
            return int(c.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0])

    # ---- gold set -----------------------------------------------------
    def upsert_gold(self, *, set_version: str, doc_id: str, as_of: str,
                    expected_band: str, text: str, note: str | None = None) -> None:
        with self._lock, db_core.session(self.db_path) as c:
            c.execute(
                """INSERT INTO gold_set (set_version, doc_id, as_of, expected_band, text, note)
                   VALUES (?,?,?,?,?,?)
                   ON CONFLICT (set_version, doc_id) DO UPDATE SET
                     as_of=excluded.as_of, expected_band=excluded.expected_band,
                     text=excluded.text, note=excluded.note""",
                (set_version, doc_id, as_of, expected_band, text, note),
            )

    def list_gold(self, set_version: str) -> list[dict[str, Any]]:
        with db_core.session(self.db_path) as c:
            rows = c.execute(
                "SELECT * FROM gold_set WHERE set_version=? ORDER BY doc_id", (set_version,)
            ).fetchall()
            return [dict(r) for r in rows]

    def gold_versions(self) -> list[str]:
        with db_core.session(self.db_path) as c:
            return [r[0] for r in c.execute("SELECT DISTINCT set_version FROM gold_set ORDER BY set_version")]

    def gold_coverage(self, set_version: str) -> dict[str, int]:
        """各档位的样本条数（五档齐全则返回五个键，缺档补 0）。

        金标缺档会让模型输出该档时被记成「预测错误」——不是模型判错，是评测表
        里没有那一格。gold-v6 缺 strong_bullish/strong_bearish 整整两档，实测
        把 exact 压低约 23 个百分点。故覆盖度必须是可查询的事实，不是印象。
        """
        out = {b: 0 for b in _ALL_BANDS}
        with db_core.session(self.db_path) as c:
            for band, n in c.execute(
                "SELECT expected_band, COUNT(*) FROM gold_set WHERE set_version=? GROUP BY expected_band",
                (set_version,),
            ).fetchall():
                out[band] = n
        return out

    # ---- eval runs ----------------------------------------------------
    def insert_eval_run(self, rec: dict[str, Any]) -> None:
        with self._lock, db_core.session(self.db_path) as c:
            c.execute(
                """INSERT INTO eval_runs
                   (run_id, prompt_version, model, set_version, samples, hits, hit_rate,
                    calibration_ok, report_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (rec["run_id"], rec["prompt_version"], rec["model"], rec["set_version"],
                 rec["samples"], rec["hits"], rec["hit_rate"], bool(rec["calibration_ok"]),
                 json.dumps(rec["report"], ensure_ascii=False), rec["created_at"]),
            )

    def list_eval_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with db_core.session(self.db_path) as c:
            rows = c.execute("SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["calibration_ok"] = bool(d["calibration_ok"])
                d["report"] = json.loads(d["report_json"])
                out.append(d)
            return out

    def get_eval_run(self, run_id: str) -> dict[str, Any] | None:
        with db_core.session(self.db_path) as c:
            r = c.execute("SELECT * FROM eval_runs WHERE run_id=?", (run_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["calibration_ok"] = bool(d["calibration_ok"])
            d["report"] = json.loads(d["report_json"])
            return d


def _row_to_score(row: dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    d["evidence_spans"] = json.loads(d.pop("evidence_json"))
    tj = d.pop("tier_check_json", None)
    d["strong_tier_check"] = json.loads(tj) if tj else None
    return d
