from __future__ import annotations

import networkx as nx

from hqh.services.graph_rag import IndustrialGraphRAG


def _build_graph() -> nx.DiGraph:
    g: nx.DiGraph = nx.DiGraph()
    g.add_node("crusher_a1", label="破碎机A1", **{"编号": "A1-001"})
    g.add_node("belt_u", label="上游皮带")
    g.add_node("belt_d", label="下游皮带")
    g.add_edge("belt_u", "crusher_a1", relation="feeds")
    g.add_edge("crusher_a1", "belt_d", relation="feeds")
    return g


def test_find_node_by_exact_code() -> None:
    rag = IndustrialGraphRAG(graph=_build_graph())
    result = rag.find_node_smart("现场标签 A1-001 异响", "破碎机")
    assert result and result[0][0] == "crusher_a1"
    assert result[0][1] == "破碎机A1"


def test_find_node_by_name_overlap() -> None:
    rag = IndustrialGraphRAG(graph=_build_graph())
    result = rag.find_node_smart("破碎机A1 现场冒烟", "")
    assert result and result[0][0] == "crusher_a1"


def test_find_node_no_match_returns_empty() -> None:
    rag = IndustrialGraphRAG(graph=_build_graph())
    assert rag.find_node_smart("完全无关文本", "") == []


def test_topology_context_directions() -> None:
    rag = IndustrialGraphRAG(graph=_build_graph())
    ctx = rag.get_topology_context("crusher_a1")
    assert [d["name"] for d in ctx["upstream"]] == ["上游皮带"]
    assert [d["name"] for d in ctx["downstream"]] == ["下游皮带"]


def test_topology_context_missing_node() -> None:
    rag = IndustrialGraphRAG(graph=_build_graph())
    assert rag.get_topology_context("not_exist") == {}
