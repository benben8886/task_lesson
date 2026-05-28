"""手册检索服务：节点 → 片段 + 语义/关键词混合检索。

PROCESS 类工艺问答的检索策略：
  1) 优先用 LangChain + FAISS 做语义检索（向量相似度）；
  2) 若向量栈不可用或召回为空，回退到关键词全文检索（保留原行为）。
"""
from __future__ import annotations

import re

from hqh.core.logging import get_logger
from hqh.repository.manual_loader import iter_kb_files, load_node_map, read_manual
from hqh.services.vector_store import get_manual_vector_store

logger = get_logger(__name__)


class LocalKnowledgeGraph:
    """本地手册检索（TXT）。"""

    def __init__(self) -> None:
        self.node_map: dict[str, list[str]] = load_node_map()

    def get_manual_content(self, node_id: str, max_chars: int = 3000) -> str:
        """根据节点 ID 取出关联手册片段（精确取回，不走语义）。"""
        chunk_ids = self.node_map.get(node_id, [])
        if not chunk_ids:
            return ""
        parts: list[str] = []
        for filename in chunk_ids:
            text = read_manual(filename)
            if text is not None:
                parts.append(f"--- 来源: {filename} ---\n{text}")
        return "\n\n".join(parts)[:max_chars]

    def search_semantic(self, query: str, max_chars: int = 2000) -> str:
        """语义检索（FAISS + 中文 Embedding）。失败返回空串。"""
        if not query:
            return ""
        vs = get_manual_vector_store()
        if vs is None:
            return ""
        return vs.search(query, max_chars=max_chars)

    def search_by_keywords(self, keywords: list[str], max_chars: int = 2000) -> str:
        """关键词命中段落检索（语义检索的兜底）。"""
        if not keywords:
            return ""

        results: list[tuple[int, str]] = []
        for path in iter_kb_files():
            try:
                text = path.read_text(encoding="utf-8")
            except Exception:
                continue

            paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
            for para in paragraphs:
                hit = sum(1 for kw in keywords if kw in para)
                if hit > 0:
                    results.append((hit, f"[来源:{path.name}]\n{para}"))

        if not results:
            return ""
        results.sort(key=lambda x: x[0], reverse=True)
        return "\n\n".join(r[1] for r in results[:5])[:max_chars]

    def search(
        self,
        query: str,
        keywords: list[str] | None = None,
        max_chars: int = 2000,
    ) -> str:
        """混合检索：语义优先，关键词兜底。

        - query: 用户原始问题（用于语义向量比对）
        - keywords: 已切分关键词；语义检索失败时回退使用
        """
        doc = self.search_semantic(query, max_chars=max_chars)
        if doc:
            return doc
        if keywords:
            logger.info("[ManualRAG] 语义检索为空，回退关键词检索")
            return self.search_by_keywords(keywords, max_chars=max_chars)
        return ""
