"""共享依赖项：graph + 安全依赖。

旧的 CoalPlantAgent 单例已删除；编译好的 LangGraph 通过 app.state 暴露给 routers。
"""
from __future__ import annotations

from typing import Any

from fastapi import Request

from hqh.core.errors import HQHError
from hqh.core.security import require_api_key  # noqa: F401  # 透出给 router 引用


def get_graph(request: Request) -> Any:
    """从 FastAPI app.state 取已编译的 LangGraph。lifespan 未启动时抛 HQHError。"""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HQHError("LangGraph 尚未初始化", code="graph_not_ready")
    return graph
