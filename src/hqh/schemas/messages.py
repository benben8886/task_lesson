"""API 请求/响应模型。

历史 API 使用 multipart/form-data + Form 字段，未来若改 JSON 可在此扩展。
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class StandardResponse(BaseModel):
    """对外返回的统一响应包络。"""

    request_id: str
    status_code: int = 200
    message: str = "success"
    outputs: str | None = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    session_id: str | None = None


class ErrorResponse(BaseModel):
    request_id: str | None = None
    status_code: int
    message: str
    code: str = "internal_error"


Intent = Literal["CHITCHAT", "IDENTIFY", "STATUS", "DIAGNOSIS", "PROCESS"]


class VisualInfo(BaseModel):
    """视觉分析结构化结果。"""

    is_industrial: bool = False
    ocr_text: str = ""
    device_category: str = ""
    status: str = ""
