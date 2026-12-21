#!/usr/bin/env python3
"""把 SQLite 生产库导入共享 PostgreSQL（幂等，可重复执行）。

流程：
1. 从 SQLite 枚举业务表与列（排除 sqlite_sequence）。
2. 连接 PG，按包内幂等 DDL 建表（``CREATE TABLE IF NOT EXISTS``）。
3. ``TRUNCATE ... RESTART IDENTITY CASCADE`` 清空目标表（幂等重建，可重复跑）。
4. 批量写入；布尔列把 SQLite 的 0/1 归一为 ``bool``。
5. 行数 + 抽样字段对拍（每表至多 ``--sample`` 行，按主键匹配）。

用法：
    FD_SENTIMENT_PG_URI=postgresql://... python3 scripts/import_sqlite_to_pg.py \
        --sqlite /path/fd_sentiment.db [--no-truncate] [--sample 100]
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import psycopg
from psycopg import sql

from fd_sentiment.storage import SCHEMA_PG as SCORE_DDL
from fd_sentiment.tasks import SCHEMA_PG as TASK_DDL

DDL = SCORE_DDL + "\n" + TASK_DDL

#: SQLite 以 0/1 存布尔；PG 列为 BOOLEAN，导入时归一。
BOOLEAN_COLS = {"calibration_ok", "ok"}

#: 各表主键列（抽样按主键匹配；缺省退化为行序）。
PRIMARY_KEYS: dict[str, list[str]] = {
    "scores": ["doc_id", "content_hash", "prompt_version", "model"],
    "gold_set": ["set_version", "doc_id"],
    "eval_runs": ["run_id"],
    "llm_calls": ["id"],
    "tasks": ["task_id"],
    "task_items": ["task_id", "item_key"],
}

#: 带 BIGSERIAL 主键的表：导入显式 id 后需把序列对齐到 MAX(id)。
SERIAL_TABLES = {"scores", "gold_set", "eval_runs", "llm_calls"}

EXCLUDE_TABLES = {"sqlite_sequence"}


def sqlite_tables(con: sqlite3.Connection) -> list[str]:
    return [
        r[0]
        for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        if r[0] not in EXCLUDE_TABLES
    ]


def sqlite_columns(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


def normalize(col: str, val: object) -> object:
    if val is None:
        return None
    if col in BOOLEAN_COLS:
        return bool(val)
    return val


def values_match(a: object, b: object) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return False
    return str(a) == str(b)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sqlite", required=True, help="源 SQLite 文件路径")
    ap.add_argument(
        "--pg-uri",
        default=os.environ.get("FD_SENTIMENT_PG_URI", ""),
        help="PG 连接串；缺省读 FD_SENTIMENT_PG_URI",
    )
    ap.add_argument("--sample", type=int, default=100, help="每表抽样对拍行数")
    ap.add_argument(
        "--no-truncate",
        action="store_true",
        help="导入前不清空目标表（默认清空重建，保证幂等）",
    )
    args = ap.parse_args()

    if not args.pg_uri:
        print("error: 缺少 PG 连接串（--pg-uri 或 FD_SENTIMENT_PG_URI）", file=sys.stderr)
        return 1

    sq = sqlite3.connect(args.sqlite)
    sq.row_factory = sqlite3.Row
    tables = sqlite_tables(sq)
    print(f"[sqlite] {args.sqlite} 表：{tables}")

    pg = psycopg.connect(args.pg_uri, autocommit=False)
    try:
        # 1. 幂等建表
        for stmt in [s.strip() for s in DDL.split(";") if s.strip()]:
            pg.execute(stmt)
        pg.commit()

        # 2. 清空重建
        if not args.no_truncate:
            pg.execute(
                sql.SQL("TRUNCATE TABLE {} RESTART IDENTITY CASCADE").format(
                    sql.SQL(", ").join(sql.Identifier(t) for t in tables)
                )
            )
            pg.commit()

        # 3. 逐表导入 + 行数/抽样对拍
        failures: list[str] = []
        for table in tables:
            cols = sqlite_columns(sq, table)
            rows = sq.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
            if rows:
                insert = sql.SQL(
                    "INSERT INTO {} ({}) VALUES ({})"
                ).format(
                    sql.Identifier(table),
                    sql.SQL(", ").join(sql.Identifier(c) for c in cols),
                    sql.SQL(", ").join(sql.Placeholder() for _ in cols),
                )
                cur = pg.cursor()
                cur.executemany(
                    insert,
                    [tuple(normalize(c, r[c]) for c in cols) for r in rows],
                )
            pg.commit()

            # 自增主键序列对齐到 MAX(id)，避免后续写入撞主键。
            if table in SERIAL_TABLES:
                pg.execute(
                    "SELECT setval(pg_get_serial_sequence(%s, 'id'),"
                    " COALESCE((SELECT MAX(id) FROM " + table + "), 1),"
                    " (SELECT MAX(id) FROM " + table + ") IS NOT NULL)",
                    (table,),
                )
                pg.commit()

            sq_count = len(rows)
            pg_count = pg.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

            # 抽样对拍
            pks = PRIMARY_KEYS.get(table, [])
            mismatch = 0
            details: list[str] = []
            if pks and sq_count:
                order = ", ".join(pks)
                sq_sample = {
                    tuple(r[k] for k in pks): dict(r)
                    for r in sq.execute(
                        f"SELECT {', '.join(cols)} FROM {table} ORDER BY {order} LIMIT {args.sample}"
                    )
                }
                pg_rows = pg.execute(
                    sql.SQL(
                        "SELECT {} FROM {} ORDER BY {} LIMIT {}"
                    ).format(
                        sql.SQL(", ").join(sql.Identifier(c) for c in cols),
                        sql.Identifier(table),
                        sql.SQL(", ").join(sql.Identifier(k) for k in pks),
                        args.sample,
                    )
                ).fetchall()
                pg_sample = {tuple(r[cols.index(k)] for k in pks): dict(zip(cols, r)) for r in pg_rows}

                for key, srow in sq_sample.items():
                    prow = pg_sample.get(key)
                    if prow is None:
                        mismatch += 1
                        if len(details) < 5:
                            details.append(f"缺行 key={key}")
                        continue
                    for c in cols:
                        if not values_match(srow[c], prow[c]):
                            mismatch += 1
                            if len(details) < 5:
                                details.append(f"key={key} 列 {c}: sqlite={srow[c]!r} pg={prow[c]!r}")
                            break

            status = "OK" if sq_count == pg_count and mismatch == 0 else "MISMATCH"
            print(
                f"[{status}] {table}: sqlite={sq_count} pg={pg_count} "
                f"sample={min(sq_count, args.sample)} mismatch={mismatch}"
            )
            for d in details:
                print(f"    - {d}")
            if sq_count != pg_count or mismatch:
                failures.append(table)

        if failures:
            print(f"error: 对拍未通过的表：{failures}", file=sys.stderr)
            return 1
        print("ok: 全部表行数一致，抽样字段对拍通过")
        return 0
    finally:
        pg.close()
        sq.close()


if __name__ == "__main__":
    raise SystemExit(main())
