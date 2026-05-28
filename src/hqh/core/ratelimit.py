"""按 API-KEY 维度的限流配置。

- 默认按客户端的 API-KEY 计数；缺失时退化为 IP
- 路由级速率（如 /algo/multmodel 10/min）通过装饰器 `@limiter.limit("10/minute")` 应用
"""
from __future__ import annotations

from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address


def _key_func(request: Request) -> str:
    """优先使用 API-KEY 作为限流键，缺失时回落到 IP。"""
    api_key = request.headers.get("API-KEY")
    if api_key:
        return f"key:{api_key}"
    return f"ip:{get_remote_address(request)}"


limiter = Limiter(key_func=_key_func, default_limits=["120/minute"])
