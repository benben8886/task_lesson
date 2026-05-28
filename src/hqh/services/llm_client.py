"""LLM 客户端工厂：集中管理 OpenAI/VLLM 兼容客户端构造。"""
from __future__ import annotations

import re
from functools import lru_cache

from openai import AsyncOpenAI, OpenAI

from hqh.core.config import get_settings


_THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def remove_think_content(text: str | None) -> str:
    """移除模型输出中的 <think>...</think> 思考链。"""
    if not text:
        return ""
    return _THINK_PATTERN.sub("", text).strip()


@lru_cache(maxsize=2)
def _client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


@lru_cache(maxsize=2)
def _async_client(base_url: str, api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


def get_text_client() -> OpenAI:
    s = get_settings()
    return _client(s.vllm_text_base, s.vllm_api_key.get_secret_value())


def get_vision_client() -> OpenAI:
    s = get_settings()
    return _client(s.vllm_vision_base, s.vllm_api_key.get_secret_value())


def get_async_text_client() -> AsyncOpenAI:
    s = get_settings()
    return _async_client(s.vllm_text_base, s.vllm_api_key.get_secret_value())


def get_async_vision_client() -> AsyncOpenAI:
    s = get_settings()
    return _async_client(s.vllm_vision_base, s.vllm_api_key.get_secret_value())
