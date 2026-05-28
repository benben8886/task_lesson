"""手册语义检索：基于 LangChain + FAISS + 中文 Embedding。

设计要点：
- 单例懒加载：首次调用 get_manual_vector_store() 才构建索引；之后复用。
- 索引落盘：构建后写入 settings.vector_index_dir，下次启动直接 load，避免重算。
- 失败降级：若 langchain/faiss/embedding 模型不可用，返回 None；调用方需自行回退到关键词检索。
- 仅检索 PROCESS 工艺类长文本，不替代 node_id → 手册片段的精确取回。
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from hqh.core.config import get_settings
from hqh.core.logging import get_logger
from hqh.repository.manual_loader import get_kb_dir, iter_kb_files

if TYPE_CHECKING:  # pragma: no cover
    from langchain_community.vectorstores import FAISS

logger = get_logger(__name__)

_store: "ManualVectorStore | None" = None
_lock = Lock()


class ManualVectorStore:
    """手册片段的语义检索器（FAISS + BGE）。"""

    def __init__(self, vectorstore: "FAISS") -> None:
        self._vs = vectorstore

    def search(self, query: str, k: int | None = None, max_chars: int | None = None) -> str:
        """语义检索 Top-K 片段，按"来源"分块拼接，受 max_chars 截断。"""
        if not query:
            return ""
        settings = get_settings()
        k = k or settings.vector_top_k
        max_chars = max_chars or settings.vector_max_chars
        try:
            docs = self._vs.similarity_search(query, k=k)
        except Exception as exc:  # pragma: no cover - 防御性
            logger.warning("FAISS similarity_search 失败：%s", exc)
            return ""

        parts: list[str] = []
        for d in docs:
            src = d.metadata.get("source") or d.metadata.get("file_name") or "未知来源"
            src_name = Path(str(src)).name
            parts.append(f"[来源:{src_name}]\n{d.page_content.strip()}")
        return "\n\n".join(parts)[:max_chars]


def _load_or_build_vectorstore() -> "FAISS | None":
    """优先 load 已有索引；不存在则扫描 kb_dir 构建并落盘。"""
    try:
        from langchain_community.document_loaders import TextLoader
        from langchain_community.vectorstores import FAISS
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as exc:
        logger.warning(
            "未安装向量检索依赖（langchain-community/langchain-huggingface/faiss-cpu）：%s",
            exc,
        )
        return None

    settings = get_settings()
    index_dir = Path.cwd() / settings.vector_index_dir

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True},
    )

    # 1) 已有索引：直接 load
    if (index_dir / "index.faiss").exists():
        try:
            vs = FAISS.load_local(
                str(index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("[VectorStore] 已加载落盘索引：%s", index_dir)
            return vs
        except Exception as exc:
            logger.warning("[VectorStore] 加载落盘索引失败，将重建：%s", exc)

    # 2) 全量��建
    files = iter_kb_files()
    if not files:
        logger.warning("[VectorStore] 知识库目录为空：%s", get_kb_dir())
        return None

    docs = []
    for path in files:
        try:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
        except Exception as exc:
            logger.warning("[VectorStore] 跳过加载失败的手册 %s：%s", path.name, exc)

    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.vector_chunk_size,
        chunk_overlap=settings.vector_chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("[VectorStore] 切分 %d 个文档 → %d 段，开始向量化…", len(docs), len(chunks))

    vs = FAISS.from_documents(chunks, embeddings)

    try:
        index_dir.mkdir(parents=True, exist_ok=True)
        vs.save_local(str(index_dir))
        logger.info("[VectorStore] 索引已落盘：%s", index_dir)
    except Exception as exc:
        logger.warning("[VectorStore] 索引落盘失败（不影响本次检索）：%s", exc)

    return vs


def get_manual_vector_store() -> ManualVectorStore | None:
    """单例访问器；构建失败返回 None，调用方应回退关键词检索。"""
    global _store
    if _store is not None:
        return _store
    with _lock:
        if _store is not None:
            return _store
        vs = _load_or_build_vectorstore()
        if vs is None:
            return None
        _store = ManualVectorStore(vs)
        return _store


def reset_manual_vector_store() -> None:
    """测试用：清空单例，强制下次重建。"""
    global _store
    with _lock:
        _store = None
