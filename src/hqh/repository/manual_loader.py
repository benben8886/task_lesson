"""手册片段加载器。"""
from __future__ import annotations

import json
from pathlib import Path

from hqh.core.config import get_settings
from hqh.core.errors import KnowledgeAssetError
from hqh.core.logging import get_logger

logger = get_logger(__name__)


def load_node_map(map_file: str | None = None) -> dict[str, list[str]]:
    """加载 node_id → 手册文件名列表 的映射。"""
    settings = get_settings()
    name = map_file or settings.node_map_file
    path = settings.resolve_resource(name)
    if not path.exists():
        logger.warning("映射文件不存在：%s", path)
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise KnowledgeAssetError(f"映射文件解析失败：{exc}") from exc
    return data or {}


def get_kb_dir() -> Path:
    """返回手册片段所在目录。"""
    settings = get_settings()
    return settings.resolve_resource(settings.kb_dir)


def read_manual(filename: str) -> str | None:
    """读取单个手册片段。失败返回 None 并记录日志，不抛异常（避免单文件损坏拖垮整条链路）。"""
    if not filename.endswith(".txt"):
        filename = filename + ".txt"
    path = get_kb_dir() / filename
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        logger.warning("读取文档 %s 失败：%s", filename, exc)
        return None


def iter_kb_files() -> list[Path]:
    """枚举知识库目录下的全部手册片段。"""
    kb = get_kb_dir()
    if not kb.exists():
        return []
    try:
        return [p for p in kb.iterdir() if p.suffix == ".txt"]
    except OSError as exc:
        logger.warning("无法列举知识库目录 %s：%s", kb, exc)
        return []
