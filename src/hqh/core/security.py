"""API-Key 鉴权依赖。"""
from __future__ import annotations

from fastapi import Header, HTTPException, status

from hqh.core.config import get_settings


def require_api_key(
    api_key: str | None = Header(default=None, alias="API-KEY", description="API 密钥"),
) -> str:
    """FastAPI 依赖：校验请求头中的 API-Key。

    - 白名单为空时（仅 dev 场景），放行任意值；其它环境必须配置白名单。
    - 命中白名单则返回该 key，可供下游做按 Key 限流/审计使用。
    """
    settings = get_settings()
    valid = settings.api_key_set

    if not valid:
        if settings.env == "dev":
            return api_key or "anonymous-dev"
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="服务未配置 API-Key 白名单",
        )

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少 API-KEY 请求头",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if api_key not in valid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API-KEY 无效",
        )
    return api_key
