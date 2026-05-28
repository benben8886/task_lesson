"""多模态（图文）问答接口。"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any
from uuid import uuid4

import pytz
from fastapi import APIRouter, Depends, Form, HTTPException

from hqh.api.deps import get_graph
from hqh.core.logging import get_logger
from hqh.core.security import require_api_key

logger = get_logger(__name__)
router = APIRouter(tags=["multimodal"])


def _resolve_thread_id(session_id: str | None, request_id: str) -> str:
    if session_id:
        return session_id
    return f"oneshot:{request_id}:{uuid4().hex[:8]}"


@router.post("/algo/multmodel")
async def process_image(
    request_id: str = Form(..., description="请求ID"),
    image: str = Form(..., description="图片的base64编码"),
    text: str = Form(..., description="用户输入文本"),
    session_id: str | None = Form(None, description="多轮会话 ID，可选"),
    _api_key: str = Depends(require_api_key),
    graph: Any = Depends(get_graph),
) -> dict:
    logger.info("接收到多模态请求 request_id=%s text=%s...", request_id, text[:50])
    if not image:
        raise HTTPException(status_code=400, detail="图片数据为空")

    thread_id = _resolve_thread_id(session_id, request_id)
    try:
        start = time.time()
        result = await graph.ainvoke(
            {
                "user_query": text,
                "image_base64": image,
                "request_id": request_id,
                "session_id": session_id,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        logger.info("处理耗时: %.5f s", time.time() - start)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("处理请求时发生未知错误: %s", exc)
        raise HTTPException(status_code=500, detail=f"内部服务器错误: {exc}") from exc

    final_answer = result.get("answer") if isinstance(result, dict) else None
    return {
        "request_id": request_id,
        "status_code": 200,
        "message": "success",
        "outputs": final_answer,
        "timestamp": datetime.now(pytz.utc).isoformat().replace("+00:00", "Z"),
        "session_id": session_id,
    }
