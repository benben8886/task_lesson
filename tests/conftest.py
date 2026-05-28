"""pytest 全局 fixtures。"""
from __future__ import annotations

import os

import pytest

# 在 settings 被任何模块 import 之前注入测试用环境变量
os.environ.setdefault("HQH_ENV", "dev")
os.environ.setdefault("HQH_API_KEYS", "test-key-123")


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    """每个测试前清空 settings 缓存，确保环境变量改动生效。"""
    from hqh.core.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
