"""async_chat_completion 的重试 + 指标行为。"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import APIConnectionError

from hqh.core.metrics import llm_calls_total
from hqh.services.llm_resilience import async_chat_completion


def _labels_value(counter, **labels) -> float:
    return counter.labels(**labels)._value.get()


def _make_async_client(side_effect) -> MagicMock:
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=side_effect)
    return client


@pytest.mark.asyncio
async def test_async_chat_completion_ok_increments_metric() -> None:
    before = _labels_value(llm_calls_total, purpose="qa", model="m", outcome="ok")
    sentinel = MagicMock()
    client = _make_async_client([sentinel])
    res = await async_chat_completion(client, purpose="qa", model="m", messages=[])
    assert res is sentinel
    after = _labels_value(llm_calls_total, purpose="qa", model="m", outcome="ok")
    assert after == before + 1


@pytest.mark.asyncio
async def test_async_chat_completion_retries_then_succeeds() -> None:
    sentinel = MagicMock()
    conn_err = APIConnectionError(request=httpx.Request("POST", "http://x"))
    client = _make_async_client([conn_err, conn_err, sentinel])
    res = await async_chat_completion(client, purpose="qa", model="m", messages=[])
    assert res is sentinel
    assert client.chat.completions.create.await_count == 3


@pytest.mark.asyncio
async def test_async_chat_completion_returns_none_on_exhaustion() -> None:
    conn_err = APIConnectionError(request=httpx.Request("POST", "http://x"))
    client = _make_async_client([conn_err, conn_err, conn_err])
    before = _labels_value(llm_calls_total, purpose="qa", model="m", outcome="error")
    res = await async_chat_completion(client, purpose="qa", model="m", messages=[])
    assert res is None
    after = _labels_value(llm_calls_total, purpose="qa", model="m", outcome="error")
    assert after == before + 1


@pytest.mark.asyncio
async def test_async_chat_completion_raises_when_requested() -> None:
    from hqh.core.errors import LLMServiceError

    conn_err = APIConnectionError(request=httpx.Request("POST", "http://x"))
    client = _make_async_client([conn_err, conn_err, conn_err])
    with pytest.raises(LLMServiceError):
        await async_chat_completion(
            client, purpose="qa", model="m", raise_on_error=True, messages=[]
        )
