"""FastAPI 应用入口：装配路由、异常处理、lifespan。

lifespan 启动顺序：
  configure_logging → 注册中间件 → open mysql pool → open checkpointer (WAL)
  → build_graph → 注入 app.state → 启动 checkpoint cleanup 后台任务 → yield

关闭顺序（finally）：
  cancel cleanup task → close checkpointer → close mysql pool
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from hqh.api.routers import health, multimodal, text
from hqh.core.config import get_settings
from hqh.core.errors import HQHError
from hqh.core.logging import configure_logging, get_logger
from hqh.domain.graph import build_graph
from hqh.domain.graph.checkpoint import (
    cleanup_old_checkpoints,
    close_checkpointer,
    open_checkpointer,
)
from hqh.repository.mysql_async import close_pool, init_pool

logger = get_logger(__name__)


async def _cleanup_loop(conn, interval_seconds: int) -> None:
    """周期性清理 oneshot:* checkpoint。被 cancel 时静默退出。"""
    try:
        while True:
            await asyncio.sleep(interval_seconds)
            await cleanup_old_checkpoints(conn)
    except asyncio.CancelledError:
        return


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("应用启动 env=%s", settings.env)

    cleanup_task: asyncio.Task | None = None
    saver = None
    saver_conn = None
    pool_opened = False
    try:
        await init_pool()
        pool_opened = True

        saver, saver_conn = await open_checkpointer(settings.checkpoint_db_path)
        graph = build_graph(saver)
        app.state.graph = graph
        app.state.checkpointer = saver
        logger.info("LangGraph 编译完成")

        cleanup_task = asyncio.create_task(
            _cleanup_loop(saver_conn, settings.checkpoint_cleanup_interval_seconds),
            name="checkpoint-cleanup",
        )

        yield
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()
            try:
                await cleanup_task
            except Exception:
                pass
        if saver_conn is not None:
            await close_checkpointer(saver_conn)
        if pool_opened:
            await close_pool()
        logger.info("应用已优雅关闭")


app = FastAPI(title="Industrial Language Model API", version="2.0.0", lifespan=lifespan)

# correlation_id 中间件：为每个请求注入 X-Request-ID，structlog 自动绑定
app.add_middleware(CorrelationIdMiddleware)


@app.exception_handler(HQHError)
async def _hqh_error_handler(_: Request, exc: HQHError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status_code": exc.status_code,
            "code": exc.code,
            "message": str(exc),
        },
    )


app.include_router(health.router)
app.include_router(text.router)
app.include_router(multimodal.router)
