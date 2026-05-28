"""LangGraph 拓扑装配编译验证：不应在 import 或 compile 阶段抛异常。"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver


def test_build_graph_compiles_with_memory_saver() -> None:
    from hqh.domain.graph import build_graph

    app = build_graph(MemorySaver())
    assert app is not None


def test_build_graph_compiles_without_checkpointer() -> None:
    from hqh.domain.graph import build_graph

    app = build_graph(None)
    assert app is not None
