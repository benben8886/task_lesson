"""健康检查路由（无鉴权）。"""
from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/")
async def root() -> dict:
    return {
        "message": "工业智能体服务已启动 (Encrypted & Packaged Version)",
        "status": "active",
    }


@router.get("/health")
async def health_check() -> dict:
    return {"status": "healthy"}
