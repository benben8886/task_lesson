"""图谱检索服务：基于 networkx 的实体链接与上下游拓扑。"""
from __future__ import annotations

import re

import networkx as nx

from hqh.core.logging import get_logger
from hqh.repository.kg_loader import load_graph

logger = get_logger(__name__)


class IndustrialGraphRAG:
    """图谱引擎：支持上下游查询与实体链接。"""

    def __init__(self, graph: nx.DiGraph | None = None) -> None:
        self.graph: nx.DiGraph = graph if graph is not None else load_graph()

    def find_node_smart(
        self, ocr_text: str, visual_keyword: str
    ) -> list[tuple[str, str, str | None]]:
        """按编号 → OCR 包含 → 名称重叠 → 视觉关键词 的优先级匹配设备节点。"""
        candidates = []
        ocr_numbers = re.findall(r"\d+", ocr_text) if ocr_text else []

        for n, attr in self.graph.nodes(data=True):
            score = 0
            reason: list[str] = []
            hit_code: str | None = None
            kg_codes_raw = str(attr.get("编号") or attr.get("code") or "")
            kg_codes = re.split(r"[\\/;,、\s]", kg_codes_raw)

            for num in ocr_numbers:
                if len(num) >= 3:
                    for kg_code in kg_codes:
                        if kg_code and num == kg_code:
                            score += 1000
                            reason.append(f"编号精准命中[{num}]")
                            hit_code = num
                            break

            if score == 0 and ocr_text:
                for kg_code in kg_codes:
                    if kg_code and len(kg_code) >= 3 and kg_code in ocr_text:
                        score += 1000
                        reason.append(f"OCR包含编号[{kg_code}]")
                        hit_code = kg_code
                        break

            name = attr.get("label", "")
            if name and ocr_text:
                overlap = set(name) & set(ocr_text)
                if len(overlap) >= 2:
                    score += len(overlap) * 2
                    if name in ocr_text:
                        score += 20
                    reason.append(f"名称重叠{len(overlap)}字")

            if score == 0 and visual_keyword and name and visual_keyword in name:
                score += 5
                reason.append(f"视觉[{visual_keyword}]")

            if score > 0:
                candidates.append(
                    {
                        "id": n,
                        "label": name,
                        "score": score,
                        "reason": "+".join(reason),
                        "hit_code": hit_code,
                    }
                )

        if not candidates:
            return []
        candidates.sort(key=lambda x: x["score"], reverse=True)
        best = candidates[0]
        logger.info(
            "[SmartFind] 匹配: %s (得分:%s, 依据:%s)", best["label"], best["score"], best["reason"]
        )
        return [(best["id"], best["label"], best["hit_code"])]

    def get_topology_context(self, node_id: str) -> dict:
        """返回节点的上下游邻接信息。"""
        if node_id not in self.graph:
            return {}
        ctx = {"center": node_id, "downstream": [], "upstream": []}
        for suc in self.graph.successors(node_id):
            name = self.graph.nodes[suc].get("label") or str(suc)
            ctx["downstream"].append({"id": suc, "name": name})
        for pre in self.graph.predecessors(node_id):
            name = self.graph.nodes[pre].get("label") or str(pre)
            ctx["upstream"].append({"id": pre, "name": name})
        return ctx
