"""知识图谱加载器。"""
from __future__ import annotations

import json

import networkx as nx

from hqh.core.config import get_settings
from hqh.core.errors import KnowledgeAssetError
from hqh.core.logging import get_logger

logger = get_logger(__name__)


def load_graph(kg_file: str | None = None) -> nx.DiGraph:
    """从 JSON 文件加载知识图谱并构造 networkx 有向图。"""
    settings = get_settings()
    name = kg_file or settings.kg_file
    path = settings.resolve_resource(name)

    if not path.exists():
        raise KnowledgeAssetError(f"图谱文件不存在：{path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise KnowledgeAssetError(f"图谱文件解析失败：{exc}") from exc

    graph: nx.DiGraph = nx.DiGraph()
    for node in data.get("nodes", []):
        graph.add_node(node["id"], label=node["name"], **node.get("properties", {}))
    for edge in data.get("edges", []):
        graph.add_edge(edge["source"], edge["target"], relation=edge["relation"])

    logger.info("图谱加载成功，节点数=%d 边数=%d", graph.number_of_nodes(), graph.number_of_edges())
    return graph
