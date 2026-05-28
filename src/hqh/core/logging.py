"""结构化日志：standard logging + structlog 桥接。

- prod：JSON 输出，便于 Loki/Promtail/ELK 摄入
- dev：彩色控制台，便于本地调试
- 自动注入 correlation-id（由 asgi-correlation-id 中间件生成或继承请求头）
- 兼容旧代码：`logging.getLogger(__name__).info(...)` 仍可用
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from asgi_correlation_id.context import correlation_id

_CONFIGURED = False


def _add_correlation_id(_: Any, __: str, event_dict: dict) -> dict:
    """structlog 处理器：把 correlation-id 注入每条日志。"""
    cid = correlation_id.get()
    if cid:
        event_dict["correlation_id"] = cid
    return event_dict


def configure_logging(level: str = "INFO", *, json_logs: bool = False) -> None:
    """幂等初始化全局日志。

    Args:
        level: 日志级别字符串
        json_logs: True → JSON 行格式（生产）；False → 彩色控制台（dev）
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        timestamper,
        _add_correlation_id,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if json_logs:
        renderer: Any = structlog.processors.JSONRenderer(ensure_ascii=False)
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level.upper())),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(level.upper())

    for noisy in ("httpx", "httpcore", "openai", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """返回 structlog logger；调用方式与标准 logger 兼容。"""
    return structlog.stdlib.get_logger(name)
