"""aiomysql 连接池：在 lifespan 中显式 init/close，业务层通过 acquire() 获取连接。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import aiomysql

from hqh.core.config import Settings, get_settings
from hqh.core.errors import DatabaseError
from hqh.core.logging import get_logger

logger = get_logger(__name__)

_pool: aiomysql.Pool | None = None


def _kwargs(settings: Settings) -> dict:
    return {
        "host": settings.mysql_host,
        "port": settings.mysql_port,
        "user": settings.mysql_user,
        "password": settings.mysql_pass.get_secret_value(),
        "db": settings.mysql_db,
        "charset": "utf8mb4",
        "autocommit": True,
        "minsize": settings.mysql_pool_min,
        "maxsize": settings.mysql_pool_size,
    }


async def init_pool() -> aiomysql.Pool:
    """在应用 lifespan 启动阶段调用一次。重复调用幂等。"""
    global _pool
    if _pool is not None:
        return _pool
    settings = get_settings()
    try:
        _pool = await aiomysql.create_pool(**_kwargs(settings))
    except Exception as exc:
        logger.error("aiomysql 连接池初始化失败：%s", exc)
        raise DatabaseError(f"数据库不可用：{exc}") from exc
    logger.info(
        "aiomysql pool ready",
        host=settings.mysql_host,
        port=settings.mysql_port,
        db=settings.mysql_db,
        minsize=settings.mysql_pool_min,
        maxsize=settings.mysql_pool_size,
    )
    return _pool


async def close_pool() -> None:
    """优雅关闭。lifespan finally 中调用。"""
    global _pool
    if _pool is None:
        return
    _pool.close()
    await _pool.wait_closed()
    _pool = None
    logger.info("aiomysql pool closed")


def get_pool() -> aiomysql.Pool:
    if _pool is None:
        raise DatabaseError("aiomysql 连接池未初始化")
    return _pool


@asynccontextmanager
async def acquire() -> AsyncIterator[aiomysql.Connection]:
    """从池中借一个连接；异常统一抛 DatabaseError。"""
    pool = get_pool()
    try:
        async with pool.acquire() as conn:
            yield conn
    except DatabaseError:
        raise
    except Exception as exc:
        logger.error("aiomysql 获取连接失败：%s", exc)
        raise DatabaseError(f"数据库连接异常：{exc}") from exc
