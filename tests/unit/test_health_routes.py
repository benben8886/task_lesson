from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hqh.api.routers import health


def test_root() -> None:
    """root/health 只看路由本身，跳过 app.lifespan（需要 Agent 初始化）。"""
    app = FastAPI()
    app.include_router(health.router)
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "active"


def test_health() -> None:
    app = FastAPI()
    app.include_router(health.router)
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"
