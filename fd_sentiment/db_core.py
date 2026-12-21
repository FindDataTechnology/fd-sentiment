"""DB 后端选择与统一会话：共享 PG 优先，未配置显式回退 SQLite。

环境变量：
- ``FD_SENTIMENT_PG_URI``：非空 → 走 cheap-ts 共享 PostgreSQL（psycopg3 同步连接）。
- ``FD_SENTIMENT_DB``：SQLite 文件路径，仅在 PG 未配置时使用（本地开发/测试回退）。

纪律：
- 设了 PG URI 但 psycopg 缺失时直接报错，**不**静默回退 SQLite——避免把数据误写进本地库。
- 未设 PG URI 时行为与原 SQLite 实现保持一致。
- 连接模型与原实现一致：每次操作独立连接（PG 分支每次会话新开一条连接）。
- 占位符统一写 SQLite 风格 ``?``；PG 分支在执行前翻译成 ``%s``。
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:  # pragma: no cover - 取决于运行环境是否装了驱动
    import psycopg

    _HAS_PSYCOPG = True
except ImportError:  # pragma: no cover
    psycopg = None  # type: ignore
    _HAS_PSYCOPG = False

PG_URI_ENV = "FD_SENTIMENT_PG_URI"
SQLITE_DB_ENV = "FD_SENTIMENT_DB"


def pg_uri() -> str:
    return os.environ.get(PG_URI_ENV, "").strip()


def use_pg() -> bool:
    """是否走共享 PG。PG 已配置但驱动缺失时抛错，禁止静默回退。"""
    if not pg_uri():
        return False
    if not _HAS_PSYCOPG:
        raise RuntimeError(
            f"{PG_URI_ENV} 已配置但 psycopg 驱动未安装；拒绝静默回退 SQLite，避免误写本地库"
        )
    return True


def is_integrity_error(exc: BaseException) -> bool:
    """兼容 SQLite 与 PG 的唯一约束/完整性冲突判定。"""
    if _HAS_PSYCOPG and isinstance(exc, psycopg.IntegrityError):
        return True
    return isinstance(exc, sqlite3.IntegrityError)


def _pg_connect() -> "psycopg.Connection":
    return psycopg.connect(pg_uri(), autocommit=False, connect_timeout=5)


# ---- 统一游标/连接封装（对上层暴露 sqlite3 同款最小接口） -----------------


class RowDict(dict):
    """sqlite3.Row 兼容的字典：支持键名、整数下标，迭代时按列序出值。"""

    def __init__(self, mapping: dict[str, Any]):
        super().__init__(mapping)
        self._keys = list(mapping.keys())

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return super().__getitem__(self._keys[key])
        return super().__getitem__(key)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.values())

    def __len__(self) -> int:
        return len(self._keys)


class _Cursor:
    def __init__(self, cur: Any, *, pg: bool):
        self._cur = cur
        self._pg = pg

    def _row(self, row: Any) -> RowDict | None:
        if row is None:
            return None
        if isinstance(row, dict):
            return RowDict(row)
        cols = [d[0] for d in self._cur.description]
        return RowDict(dict(zip(cols, row)))

    def fetchone(self) -> RowDict | None:
        return self._row(self._cur.fetchone())

    def fetchall(self) -> list[RowDict]:
        return [self._row(r) for r in self._cur.fetchall()]

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    @property
    def lastrowid(self) -> Any:
        return getattr(self._cur, "lastrowid", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cur, name)


class Conn:
    """同时包装 sqlite3.Connection 与 psycopg 连接，方法面保持一致。"""

    def __init__(self, *, pg: bool, raw: Any):
        self._pg = pg
        self._raw = raw

    @property
    def backend(self) -> str:
        return "pg" if self._pg else "sqlite"

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> _Cursor:
        if self._pg:
            sql = sql.replace("?", "%s")
        return _Cursor(self._raw.execute(sql, tuple(params)), pg=self._pg)

    def executemany(self, sql: str, seq: list[tuple[Any, ...]]) -> None:
        if self._pg:
            sql = sql.replace("?", "%s")
        self._raw.cursor().executemany(sql, seq)

    def executescript(self, sql: str) -> None:
        if self._pg:
            for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
                self._raw.execute(stmt)
        else:
            self._raw.executescript(sql)

    def commit(self) -> None:
        self._raw.commit()

    def rollback(self) -> None:
        self._raw.rollback()

    def close(self) -> None:
        self._raw.close()

    def __enter__(self) -> "Conn":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self._raw.commit()
        else:
            self._raw.rollback()


def open_connection(sqlite_path: str) -> Conn:
    """显式连接（调用方负责 close）：PG 新开连接，SQLite 打开文件。"""
    if use_pg():
        return Conn(pg=True, raw=_pg_connect())
    Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(sqlite_path, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    return Conn(pg=False, raw=conn)


@contextmanager
def session(sqlite_path: str) -> Iterator[Conn]:
    """上下文会话：PG 优先；未配置 PG 时打开 SQLite 文件。正常退出提交，异常回滚。"""
    conn = open_connection(sqlite_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
