"""统一异常体系。"""
from __future__ import annotations


class HQHError(Exception):
    """业务基异常。所有自定义异常都应继承自此。"""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class ConfigError(HQHError):
    """配置缺失或非法。"""

    status_code = 500
    code = "config_error"


class KnowledgeAssetError(HQHError):
    """知识图谱/手册文件缺失或解析失败。"""

    status_code = 500
    code = "knowledge_asset_error"


class LLMServiceError(HQHError):
    """VLLM/OpenAI 调用失败。"""

    status_code = 502
    code = "llm_unavailable"


class DatabaseError(HQHError):
    """MySQL 查询失败。"""

    status_code = 502
    code = "database_unavailable"


class InvalidRequest(HQHError):
    """请求参数非法。"""

    status_code = 400
    code = "invalid_request"
