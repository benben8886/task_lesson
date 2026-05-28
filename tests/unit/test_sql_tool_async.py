"""sql_tool.get_device_status 异步行为：SQL 拼装 + 参数 + 指标。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from hqh.core.metrics import db_queries_total
from hqh.services import sql_tool


def _labels(counter, **labels) -> float:
    return counter.labels(**labels)._value.get()


class _FakeCursor:
    def __init__(self, rows: list[dict]) -> None:
        self.execute = AsyncMock()
        self._rows = rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows
        self.last_cursor: _FakeCursor | None = None

    def cursor(self, *_args, **_kwargs):
        self.last_cursor = _FakeCursor(self._rows)
        return self.last_cursor


@pytest.fixture(autouse=True)
def _patch_acquire(monkeypatch):
    """patch acquire() 返回一个 fake 连接，便于断言 SQL/参数。"""

    captured: dict = {"conn": None}

    @asynccontextmanager
    async def fake_acquire():
        conn = _FakeConn(captured["rows"])
        captured["conn"] = conn
        yield conn

    monkeypatch.setattr(sql_tool, "acquire", fake_acquire)
    # 信号量重置，避免跨用例污染
    monkeypatch.setattr(sql_tool, "_DB_SEM", None)
    return captured


@pytest.mark.asyncio
async def test_missing_identifiers_returns_unknown_device() -> None:
    res = await sql_tool.get_device_status(device_name=None, device_code=None)
    assert "未知设备" in res


@pytest.mark.asyncio
async def test_empty_rows_returns_no_data_and_counts(_patch_acquire) -> None:
    _patch_acquire["rows"] = []
    before = _labels(db_queries_total, outcome="empty")
    res = await sql_tool.get_device_status(device_name="跳汰机A")
    assert res == "（无数据）"
    assert _labels(db_queries_total, outcome="empty") == before + 1


@pytest.mark.asyncio
async def test_rows_returned_and_formatted(_patch_acquire) -> None:
    _patch_acquire["rows"] = [
        {
            "channel_name": "跳汰机A",
            "alarm_desc": "电流偏高",
            "alarm_type": "warn",
            "alarm_time_str": "2026-05-19 10:00:00",
        }
    ]
    before = _labels(db_queries_total, outcome="ok")
    res = await sql_tool.get_device_status(device_name="跳汰机A")
    assert "跳汰机A" in res
    assert "电流偏高" in res
    assert "2026-05-19 10:00:00" in res
    assert _labels(db_queries_total, outcome="ok") == before + 1


@pytest.mark.asyncio
async def test_code_query_uses_full_code(_patch_acquire) -> None:
    _patch_acquire["rows"] = []
    await sql_tool.get_device_status(device_name="跳汰机A", device_code="TT-0201")
    cursor = _patch_acquire["conn"].last_cursor
    args = cursor.execute.await_args
    # 第二个 args 是 params tuple；前 3 个 param 分别是 date_fmt, name_like, desc_like
    _sql_str, params = args.args
    assert params[1] == "%TT-0201%"
    assert params[2] == "%TT-0201%"


@pytest.mark.asyncio
async def test_time_range_appends_between(_patch_acquire) -> None:
    _patch_acquire["rows"] = []
    await sql_tool.get_device_status(
        device_name="跳汰机A",
        start_time="2026-05-19 09:00:00",
        end_time="2026-05-19 10:00:00",
    )
    sql_str, params = _patch_acquire["conn"].last_cursor.execute.await_args.args
    assert "BETWEEN" in sql_str
    assert params[-2] == "2026-05-19 09:00:00"
    assert params[-1] == "2026-05-19 10:00:00"
    assert "LIMIT 100" in sql_str


@pytest.mark.asyncio
async def test_start_only_uses_ge_and_limit_50(_patch_acquire) -> None:
    _patch_acquire["rows"] = []
    await sql_tool.get_device_status(device_name="跳汰机A", start_time="2026-05-19 09:00:00")
    sql_str, _params = _patch_acquire["conn"].last_cursor.execute.await_args.args
    assert "alarm_time >= %s" in sql_str
    assert "LIMIT 50" in sql_str
    assert "BETWEEN" not in sql_str


@pytest.mark.asyncio
async def test_no_time_limits_to_3(_patch_acquire) -> None:
    _patch_acquire["rows"] = []
    await sql_tool.get_device_status(device_name="跳汰机A")
    sql_str, _ = _patch_acquire["conn"].last_cursor.execute.await_args.args
    assert "LIMIT 3" in sql_str


@pytest.mark.asyncio
async def test_database_error_increments_error_metric(_patch_acquire, monkeypatch) -> None:
    from hqh.core.errors import DatabaseError

    @asynccontextmanager
    async def boom():
        raise DatabaseError("blown up")
        yield  # pragma: no cover

    monkeypatch.setattr(sql_tool, "acquire", boom)
    before = _labels(db_queries_total, outcome="error")
    res = await sql_tool.get_device_status(device_name="跳汰机A")
    assert "查询出错" in res
    assert _labels(db_queries_total, outcome="error") == before + 1
