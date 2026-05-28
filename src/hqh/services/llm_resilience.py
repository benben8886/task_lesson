"""LLM 调用韧性策略：重试 + 指标埋点。

集中所有 OpenAI/VLLM 调用入口，配上：
- tenacity 指数退避（仅对网络/超时类错误重试，不对 4xx 业务错误重试）
- prometheus 指标（次数 + 时延）
"""
from __future__ import annotations

import time
from typing import Any

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from hqh.core.errors import LLMServiceError
from hqh.core.logging import get_logger
from hqh.core.metrics import llm_calls_total, llm_latency_seconds

logger = get_logger(__name__)

_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)


def _do_call(client: Any, **kwargs: Any) -> Any:
    return client.chat.completions.create(**kwargs)


async def _ado_call(client: Any, **kwargs: Any) -> Any:
    return await client.chat.completions.create(**kwargs)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
    retry=retry_if_exception_type(_RETRYABLE),
)
def _retrying_call(client: Any, **kwargs: Any) -> Any:
    return _do_call(client, **kwargs)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
    retry=retry_if_exception_type(_RETRYABLE),
)
async def _aretrying_call(client: Any, **kwargs: Any) -> Any:
    return await _ado_call(client, **kwargs)


def chat_completion(
    client: Any,
    *,
    purpose: str,
    model: str,
    raise_on_error: bool = False,
    **kwargs: Any,
) -> Any:
    """统一 LLM 调用入口。

    Args:
        purpose: 用途标签（intent/time/vision/qa/chitchat/process）
        model: 模型名（用于指标 label）
        raise_on_error: True 抛 LLMServiceError；False 返回 None 由调用方决定回退
    """
    start = time.perf_counter()
    try:
        result = _retrying_call(client, model=model, **kwargs)
    except RetryError as exc:
        # tenacity 用 reraise=True 时不会包裹；保留兼容路径
        llm_calls_total.labels(purpose=purpose, model=model, outcome="error").inc()
        logger.warning("llm_retry_exhausted", purpose=purpose, model=model, error=str(exc))
        if raise_on_error:
            raise LLMServiceError(f"LLM 调用重试耗尽：{exc}") from exc
        return None
    except _RETRYABLE as exc:
        llm_calls_total.labels(purpose=purpose, model=model, outcome="error").inc()
        logger.warning("llm_call_failed", purpose=purpose, model=model, error=str(exc))
        if raise_on_error:
            raise LLMServiceError(f"LLM 调用失败：{exc}") from exc
        return None
    except Exception as exc:
        llm_calls_total.labels(purpose=purpose, model=model, outcome="error").inc()
        logger.error("llm_unexpected_error", purpose=purpose, model=model, error=str(exc))
        if raise_on_error:
            raise LLMServiceError(f"LLM 未预期错误：{exc}") from exc
        return None
    finally:
        llm_latency_seconds.labels(purpose=purpose, model=model).observe(
            time.perf_counter() - start
        )

    llm_calls_total.labels(purpose=purpose, model=model, outcome="ok").inc()
    return result


async def async_chat_completion(
    client: Any,
    *,
    purpose: str,
    model: str,
    raise_on_error: bool = False,
    **kwargs: Any,
) -> Any:
    """异步版统一 LLM 调用入口。语义与 chat_completion 一致。"""
    start = time.perf_counter()
    try:
        result = await _aretrying_call(client, model=model, **kwargs)
    except RetryError as exc:
        llm_calls_total.labels(purpose=purpose, model=model, outcome="error").inc()
        logger.warning("llm_retry_exhausted", purpose=purpose, model=model, error=str(exc))
        if raise_on_error:
            raise LLMServiceError(f"LLM 调用重试耗尽：{exc}") from exc
        return None
    except _RETRYABLE as exc:
        llm_calls_total.labels(purpose=purpose, model=model, outcome="error").inc()
        logger.warning("llm_call_failed", purpose=purpose, model=model, error=str(exc))
        if raise_on_error:
            raise LLMServiceError(f"LLM 调用失败：{exc}") from exc
        return None
    except Exception as exc:
        llm_calls_total.labels(purpose=purpose, model=model, outcome="error").inc()
        logger.error("llm_unexpected_error", purpose=purpose, model=model, error=str(exc))
        if raise_on_error:
            raise LLMServiceError(f"LLM 未预期错误：{exc}") from exc
        return None
    finally:
        llm_latency_seconds.labels(purpose=purpose, model=model).observe(
            time.perf_counter() - start
        )

    llm_calls_total.labels(purpose=purpose, model=model, outcome="ok").inc()
    return result
