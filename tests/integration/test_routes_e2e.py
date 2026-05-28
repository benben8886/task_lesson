"""路由级端到端：MemorySaver 覆盖 + 全外部依赖打桩。

验证：
1. 文本路由完整跑完图，返回 outputs
2. multimodal 路由同上
3. 同 session_id 二次调用，aget_state 可见上一轮 answer
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver


@pytest.fixture
def patched_app(monkeypatch):
    from hqh.api.routers import multimodal, text
    from hqh.domain.graph import build_graph
    from hqh.domain.graph import nodes as gn

    # --- mock 全部外部副作用 ---
    fake_intent = MagicMock()
    fake_intent.aclassify = AsyncMock(return_value="STATUS")
    monkeypatch.setattr(gn, "AsyncIntentRouter", lambda *_a, **_k: fake_intent)

    fake_time = MagicMock()
    fake_time.aextract_time_range = AsyncMock(return_value=(None, None))
    monkeypatch.setattr(gn, "AsyncTimeExtractor", lambda *_a, **_k: fake_time)

    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())
    monkeypatch.setattr(gn, "get_async_text_client", lambda: MagicMock())

    # link_entity 走 KG，模拟"未识别"路径，最大覆盖通用分支
    fake_kg = MagicMock()
    fake_kg.find_node_smart.return_value = []
    fake_kg.get_topology_context.return_value = {}
    monkeypatch.setattr(gn, "get_kg", lambda: fake_kg)

    fake_kb = MagicMock()
    fake_kb.search.return_value = ""
    fake_kb.search_by_keywords.return_value = ""
    fake_kb.get_manual_content.return_value = ""
    monkeypatch.setattr(gn, "get_kb", lambda: fake_kb)

    # SQL 不应被调用（未识别），但兜底打桩
    monkeypatch.setattr(gn.sql_tool, "get_device_status", AsyncMock(return_value="（无数据）"))

    # LLM 生成统一返回 "OK"
    async def fake_complete(_client, *, purpose, model, messages, **_kw):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"OK[{purpose}]"))]
        )

    monkeypatch.setattr(gn, "async_chat_completion", fake_complete)

    # 鉴权放行
    monkeypatch.setattr("hqh.core.security.require_api_key", lambda: "test")

    saver = MemorySaver()
    compiled = build_graph(saver)

    app = FastAPI()
    app.state.graph = compiled
    app.state.checkpointer = saver
    app.include_router(text.router)
    app.include_router(multimodal.router)
    return app, saver


def test_text_route_runs_graph_and_returns_outputs(patched_app) -> None:
    app, _saver = patched_app
    client = TestClient(app)
    r = client.post(
        "/algo/languagemodel",
        data={"request_id": "t1", "text": "跳汰机有没有报警"},
        headers={"API-KEY": "test-key-123"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"] == "t1"
    assert body["outputs"].startswith("OK[")
    assert body["session_id"] is None


def test_multimodal_route_runs_graph(patched_app) -> None:
    app, _saver = patched_app
    client = TestClient(app)
    r = client.post(
        "/algo/multmodel",
        data={
            "request_id": "m1",
            "image": "data:image/jpeg;base64,AAAA",
            "text": "看一下这台设备",
        },
        headers={"API-KEY": "test-key-123"},
    )
    # 注：mock 视觉返回非 industrial，会被 link_entity 短路 — answer 已写，不再生成
    # 这里 visual 走的是 async_chat_completion 桩，返回 "OK[vision]" 不是 JSON，
    # 会触发 analyze_vision 的 json fallback，is_industrial=False
    # link_entity 会直接给非工业短答
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["outputs"] is not None


def test_same_session_id_persists_state(patched_app) -> None:
    """同 session_id 第二轮调用，aget_state 应能读到第一轮的 answer。"""
    app, saver = patched_app
    client = TestClient(app)

    r1 = client.post(
        "/algo/languagemodel",
        data={"request_id": "t1", "text": "第一轮", "session_id": "s-abc"},
        headers={"API-KEY": "test-key-123"},
    )
    assert r1.status_code == 200
    answer_1 = r1.json()["outputs"]
    assert r1.json()["session_id"] == "s-abc"

    # 验证 checkpoint 已写
    import asyncio

    async def read_state():
        graph = app.state.graph
        st = await graph.aget_state({"configurable": {"thread_id": "s-abc"}})
        return st

    st = asyncio.run(read_state())
    assert st is not None
    # MemorySaver 把最终 channel values 暴露在 .values
    assert st.values.get("answer") == answer_1
