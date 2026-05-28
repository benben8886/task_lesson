"""集中式配置：读取system_config.yaml 配置信息。

优先级：环境变量 > .env 文件 > system_config.yaml 默认值。
敏感字段（HQH_API_KEYS）只从环境变量读取，不从 yaml 读取。
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resource_root() -> Path:
    """返回资源根目录，兼容 PyInstaller 打包后的 _MEIPASS 与源码运行两种场景。"""
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parents[3]


def _load_yaml_defaults() -> dict:
    """从 api_configs/system_config.yaml 读取非敏感默认值。"""
    candidates = [
        _resource_root() / "api_configs" / "system_config.yaml",
        Path.cwd() / "api_configs" / "system_config.yaml",
    ]
    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("system_configs", {}) or {}
    return {}


_YAML = _load_yaml_defaults()


def _yaml(key: str, default):
    """优先取环境变量，否则回退 yaml，否则用 default。"""
    return _YAML.get(key, default)


class Settings(BaseSettings):
    """应用配置。所有字段都可通过 HQH_ 前缀的环境变量覆盖。"""

    model_config = SettingsConfigDict(
        env_prefix="HQH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- 服务 ----
    env: str = Field(default="dev", description="运行环境：dev/staging/prod")
    host: str = Field(default_factory=lambda: _yaml("HOST", "0.0.0.0"))
    port: int = Field(default_factory=lambda: int(_yaml("PORT", 8082)))
    log_level: str = Field(default="INFO")

    # ---- 安全 ----
    api_keys: str = Field(
        default="",
        description="逗号分隔的合法 API-Key 白名单",
    )

    # ---- VLLM ----
    vllm_text_base: str = Field(
        default_factory=lambda: _yaml("VLLM_TEXT_AGENT_BASE", "http://localhost:8002/v1")
    )
    vllm_vision_base: str = Field(
        default_factory=lambda: _yaml("VLLM_VISION_BASE", "http://localhost:8002/v1")
    )
    vllm_api_key: SecretStr = Field(default=SecretStr("EMPTY"))
    agent_model: str = Field(default_factory=lambda: _yaml("Agent_MODEL_PATH", "qwen-vl-32b"))
    vision_model: str = Field(default_factory=lambda: _yaml("VISION_MODEL_PATH", "qwen-vl-32b"))

    # ---- MySQL ----
    mysql_host: str = Field(default_factory=lambda: _yaml("MYSQL_HOST", "localhost"))
    mysql_port: int = Field(default_factory=lambda: int(_yaml("MYSQL_PORT", 3306)))
    mysql_user: str = Field(default_factory=lambda: _yaml("MYSQL_USER", "root"))
    mysql_pass: SecretStr = Field(default_factory=lambda: SecretStr(str(_yaml("MYSQL_PASS", ""))))
    mysql_db: str = Field(default_factory=lambda: _yaml("MYSQL_DB", ""))
    mysql_pool_min: int = Field(default=2, description="aiomysql 连接池最小连接数")
    mysql_pool_size: int = Field(default=20, description="aiomysql 连接池最大连接数")
    db_concurrency_limit: int = Field(
        default=8, description="单进程内并发 SQL 查询上限（信号量）"
    )

    # ---- LangGraph checkpoint ----
    checkpoint_db_path: str = Field(
        default="data/checkpoints.db",
        description="LangGraph SQLite checkpoint 文件路径（相对 CWD）",
    )
    checkpoint_retention_days: int = Field(
        default=7,
        description="oneshot:* 类 thread_id 的 checkpoint 保留天数",
    )
    checkpoint_cleanup_interval_seconds: int = Field(
        default=6 * 3600, description="checkpoint 清理后台任务间隔（秒）"
    )

    # ---- 知识资产 ----
    kg_file: str = Field(default_factory=lambda: _yaml("KG_FILE_NAME", "hqh_kg.json"))
    node_map_file: str = Field(
        default_factory=lambda: _yaml("NODE_MAP_FILE_NAME", "node_to_chunks_v3.json")
    )
    kb_dir: str = Field(default_factory=lambda: _yaml("KB_DIR_NAME", "knowledge_base_txt"))

    # ---- 向量检索（手册语义检索） ----
    embedding_model: str = Field(
        default_factory=lambda: _yaml("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
        description="HuggingFace 中文 embedding 模型名/本地路径",
    )
    embedding_device: str = Field(
        default_factory=lambda: _yaml("EMBEDDING_DEVICE", "cpu"),
        description="embedding 推理设备：cpu / cuda",
    )
    vector_index_dir: str = Field(
        default_factory=lambda: _yaml("VECTOR_INDEX_DIR", "data/faiss_manual"),
        description="FAISS 索引落盘目录（相对 CWD）",
    )
    vector_chunk_size: int = Field(
        default=500, description="手册切片字符数"
    )
    vector_chunk_overlap: int = Field(
        default=50, description="切片重叠字符数"
    )
    vector_top_k: int = Field(default=5, description="语义检索返回的最大段数")
    vector_max_chars: int = Field(
        default=2000, description="语义检索拼接结果的总字符上限"
    )

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"非法日志级别：{v}")
        return v

    # ---- 派生属性 ----
    @property
    def api_key_set(self) -> frozenset[str]:
        return frozenset(k.strip() for k in self.api_keys.split(",") if k.strip())

    @property
    def resource_root(self) -> Path:
        return _resource_root()

    def resolve_resource(self, relative: str) -> Path:
        """解析相对路径为绝对路径，优先打包资源目录，回退 CWD。"""
        for base in (_resource_root(), Path.cwd()):
            p = base / relative
            if p.exists():
                return p
        # 不存在时返回首选路径，由调用方负责报错
        return _resource_root() / relative


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """单例配置访问器。测试可调 get_settings.cache_clear() 重新加载。"""
    return Settings()
