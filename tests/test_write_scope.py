"""工具边界的门 K 写闸（change enforce-line-token-scope-and-iat）。

判据对着真实链路：网关真实铸出的 `line:read` 票 → 中间件验票 → 身份进
ContextVar → 工具边界（`map_errors` 按 surface annotations 判）→ read 票调
写工具被拒、函数体不执行（不写库、不调 LLM）。旧实现下第一条用例必红。
"""
from __future__ import annotations

import asyncio

import pytest

from fd_sentiment import auth
from fd_sentiment.error_mapping import map_errors
from fd_sentiment.errors import INVALID_INPUT
from fd_sentiment.line_token import (
    ENV_ISSUER,
    ENV_LINE,
    ENV_PEM,
    LINE_NAME,
    LineTokenIdentity,
)
from tests.test_line_token import ISSUER, _PUB, mint


def _ident(scope: tuple[str, ...]) -> LineTokenIdentity:
    return LineTokenIdentity(
        subject="caller-1", email=None, scope=scope, source=LINE_NAME,
        expires_at=1, jti="j-1",
    )


def _call_with(fn, identity):
    token = auth._IDENTITY.set(identity)
    try:
        return fn()
    finally:
        auth._IDENTITY.reset(token)


def test_write_tool_denied_for_read_token():
    calls: list[int] = []

    def score_document() -> dict:
        calls.append(1)
        return {"score": 0.5}

    result = _call_with(map_errors(score_document), _ident(("line:read",)))
    assert calls == [], "read 票不得执行写工具函数体（不写库/不调 LLM）"
    body = result.structured_content["error"]
    assert body["code"] == INVALID_INPUT
    assert body["reason"] == "write_scope_required"


def test_write_tool_allowed_for_write_token():
    def score_document() -> dict:
        return {"score": 0.5}

    result = _call_with(map_errors(score_document), _ident(("line:read", "line:write")))
    assert result["score"] == 0.5


def test_write_tool_allowed_without_line_identity():
    def score_document() -> dict:
        return {"score": 0.5}

    assert _call_with(map_errors(score_document), None)["score"] == 0.5


def test_read_tool_still_allowed_for_read_token():
    def get_score() -> dict:
        return {"score": 0.5}

    result = _call_with(map_errors(get_score), _ident(("line:read",)))
    assert result["score"] == 0.5


# ------------------------------------------------- 真链路：中间件 → 工具边界


def _run_middleware(token: str, downstream):
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "path": "/mcp",
        "headers": [(b"authorization", f"Bearer {token}".encode())],
    }
    asyncio.run(auth.BearerAuthMiddleware(downstream)(scope, receive, send))
    return sent


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(auth.ENV_TOKEN, raising=False)
    for env in (ENV_ISSUER, ENV_LINE, ENV_PEM):
        monkeypatch.delenv(env, raising=False)
    yield


def _enable_line_track(monkeypatch):
    monkeypatch.setenv(ENV_ISSUER, ISSUER)
    monkeypatch.setenv(ENV_LINE, LINE_NAME)
    monkeypatch.setenv(ENV_PEM, _PUB)


def test_real_read_ticket_is_denied_at_tool_boundary(monkeypatch):
    _enable_line_track(monkeypatch)
    calls: list[int] = []

    def score_document() -> dict:
        calls.append(1)
        return {"score": 0.5}

    wrapped = map_errors(score_document)
    seen: dict = {}

    async def downstream(scope, receive, send):
        seen["identity"] = auth.current_identity()
        seen["result"] = wrapped()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    _run_middleware(mint(scope="line:read"), downstream)

    assert seen["identity"] is not None, "中间件没把身份交给工具边界 = 接线断"
    assert calls == []
    assert seen["result"].structured_content["error"]["reason"] == "write_scope_required"
