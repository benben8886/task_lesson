"""节点级单测：构造 fake state → await → 断言 partial state。

外部副作用（LLM、SQL、KG/KB）全部 monkeypatch。
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hqh.domain.graph import nodes as gn
from hqh.schemas.messages import VisualInfo


def _make_chat_response(content: str) -> MagicMock:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


# ---------- classify_intent ----------


@pytest.mark.asyncio
async def test_classify_intent_returns_intent_and_clears_scratch(monkeypatch) -> None:
    fake = MagicMock()
    fake.aclassify = AsyncMock(return_value="STATUS")
    monkeypatch.setattr(gn, "AsyncIntentRouter", lambda *_a, **_k: fake)
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())

    out = await gn.classify_intent({"user_query": "Q"})
    assert out["intent"] == "STATUS"
    # 关键 scratch 字段被清洗
    assert out["target_id"] is None
    assert out["target_label"] == "未知设备"
    assert out["alarm_fragments"] == []
    assert out["manual_doc"] == ""
    assert out["answer"] == ""


# ---------- extract_time ----------


@pytest.mark.asyncio
async def test_extract_time_returns_range(monkeypatch) -> None:
    fake = MagicMock()
    fake.aextract_time_range = AsyncMock(return_value=("2026-05-19 09:00:00", "2026-05-19 10:00:00"))
    monkeypatch.setattr(gn, "AsyncTimeExtractor", lambda *_a, **_k: fake)
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())

    out = await gn.extract_time({"user_query": "过去 1 小时"})
    assert out == {"start_time": "2026-05-19 09:00:00", "end_time": "2026-05-19 10:00:00"}


# ---------- analyze_vision ----------


@pytest.mark.asyncio
async def test_analyze_vision_no_image_returns_none() -> None:
    out = await gn.analyze_vision({"image_base64": None})
    assert out == {"visual": None}


@pytest.mark.asyncio
async def test_analyze_vision_parses_json(monkeypatch) -> None:
    payload = '{"is_industrial": true, "ocr_text": "T-201", "device_category": "跳汰机", "status": "运行正常"}'
    monkeypatch.setattr(
        gn,
        "async_chat_completion",
        AsyncMock(return_value=_make_chat_response(payload)),
    )
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())

    out = await gn.analyze_vision({"image_base64": "dummybase64"})
    v = out["visual"]
    assert isinstance(v, VisualInfo)
    assert v.is_industrial is True
    assert v.ocr_text == "T-201"
    assert v.device_category == "跳汰机"


@pytest.mark.asyncio
async def test_analyze_vision_non_json_fallback(monkeypatch) -> None:
    monkeypatch.setattr(
        gn,
        "async_chat_completion",
        AsyncMock(return_value=_make_chat_response("我不知道")),
    )
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())
    out = await gn.analyze_vision({"image_base64": "dummy"})
    assert out["visual"].is_industrial is False
    assert out["visual"].device_category == "未知物体"


@pytest.mark.asyncio
async def test_analyze_vision_llm_failure_returns_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(gn, "async_chat_completion", AsyncMock(return_value=None))
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())
    out = await gn.analyze_vision({"image_base64": "x"})
    assert out["visual"].status == "视觉服务不可用"


# ---------- link_entity ----------


@pytest.mark.asyncio
async def test_link_entity_non_industrial_image_short_circuits(monkeypatch) -> None:
    v = VisualInfo(is_industrial=False, device_category="猫", status="坐在桌上")
    out = await gn.link_entity({"visual": v, "image_base64": "x", "user_query": "?"})
    assert "并不属于选煤厂的生产设备" in out["answer"]
    assert out["is_identified"] is False


@pytest.mark.asyncio
async def test_link_entity_hit_returns_target(monkeypatch) -> None:
    fake_kg = MagicMock()
    fake_kg.find_node_smart.return_value = [("node1", "跳汰机A", "TT-0201")]
    fake_kg.get_topology_context.return_value = {
        "upstream": [{"id": "u", "name": "U"}],
        "downstream": [],
    }
    monkeypatch.setattr(gn, "get_kg", lambda: fake_kg)

    out = await gn.link_entity(
        {
            "visual": VisualInfo(is_industrial=True, ocr_text="TT-0201"),
            "image_base64": "x",
            "user_query": "?",
        }
    )
    assert out["is_identified"] is True
    assert out["target_id"] == "node1"
    assert out["target_label"] == "跳汰机A"
    assert out["topo"]["upstream"][0]["name"] == "U"


@pytest.mark.asyncio
async def test_link_entity_image_visual_only_asks_user(monkeypatch) -> None:
    fake_kg = MagicMock()
    fake_kg.find_node_smart.return_value = []
    monkeypatch.setattr(gn, "get_kg", lambda: fake_kg)
    out = await gn.link_entity(
        {
            "visual": VisualInfo(is_industrial=True, ocr_text="", device_category="跳汰机"),
            "image_base64": "x",
            "user_query": "?",
        }
    )
    assert "未找到匹配的编号" in out["answer"]
    assert out["is_identified"] is False


# ---------- fetch_alarm / fetch_manual ----------


@pytest.mark.asyncio
async def test_fetch_alarm_appends_fragment(monkeypatch) -> None:
    monkeypatch.setattr(gn.sql_tool, "get_device_status", AsyncMock(return_value="ROW"))
    out = await gn.fetch_alarm(
        {"role": "self", "device_name": "T1", "device_code": "C1"}
    )
    assert out == {"alarm_fragments": [{"role": "self", "device": "T1", "text": "ROW"}]}


@pytest.mark.asyncio
async def test_fetch_manual_no_target(monkeypatch) -> None:
    out = await gn.fetch_manual({"target_id": None})
    assert out == {"manual_doc": ""}


@pytest.mark.asyncio
async def test_fetch_manual_returns_doc(monkeypatch) -> None:
    fake_kb = MagicMock()
    fake_kb.get_manual_content.return_value = "doc-text"
    monkeypatch.setattr(gn, "get_kb", lambda: fake_kb)
    out = await gn.fetch_manual({"target_id": "n1"})
    assert out == {"manual_doc": "doc-text"}


# ---------- compose_chitchat / compose_process_qa ----------


@pytest.mark.asyncio
async def test_compose_chitchat_returns_answer(monkeypatch) -> None:
    monkeypatch.setattr(
        gn,
        "async_chat_completion",
        AsyncMock(return_value=_make_chat_response("你好")),
    )
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())
    out = await gn.compose_chitchat({"user_query": "你好"})
    assert out["answer"] == "你好"


@pytest.mark.asyncio
async def test_compose_chitchat_fallback_on_llm_failure(monkeypatch) -> None:
    monkeypatch.setattr(gn, "async_chat_completion", AsyncMock(return_value=None))
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())
    out = await gn.compose_chitchat({"user_query": "你好"})
    assert "选煤厂智能助手" in out["answer"]


@pytest.mark.asyncio
async def test_compose_process_qa_with_kb(monkeypatch) -> None:
    fake_kb = MagicMock()
    fake_kb.search.return_value = "知识库片段"
    fake_kb.search_by_keywords.return_value = "知识库片段"  # 兼容旧 API
    monkeypatch.setattr(gn, "get_kb", lambda: fake_kb)
    monkeypatch.setattr(
        gn,
        "async_chat_completion",
        AsyncMock(return_value=_make_chat_response("回答")),
    )
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())
    out = await gn.compose_process_qa({"user_query": "跳汰机原理是什么"})
    assert out["answer"] == "回答"


# ---------- compose_final ----------


@pytest.mark.asyncio
async def test_compose_final_short_circuits_when_answer_set() -> None:
    out = await gn.compose_final({"answer": "已经答完"})
    assert out == {"answer": "已经答完"}


@pytest.mark.asyncio
async def test_compose_final_diagnosis_builds_prompt(monkeypatch) -> None:
    captured = {}

    async def fake_call(_client, *, purpose, model, messages, **kw):
        captured["prompt"] = messages[0]["content"]
        captured["purpose"] = purpose
        return _make_chat_response("FINAL")

    monkeypatch.setattr(gn, "async_chat_completion", fake_call)
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())

    state = {
        "intent": "DIAGNOSIS",
        "user_query": "怎么了",
        "target_label": "跳汰机A",
        "target_code": "C1",
        "match_reason": "编号匹配",
        "image_base64": None,
        "visual": None,
        "topo": {"upstream": [], "downstream": []},
        "alarm_fragments": [
            {"role": "self", "device": "跳汰机A", "text": "[12:00] T1 | 报警"}
        ],
        "manual_doc": "手册片段",
    }
    out = await gn.compose_final(state)
    assert out["answer"] == "FINAL"
    assert captured["purpose"] == "qa"
    assert "跳汰机A" in captured["prompt"]
    assert "本机数据" in captured["prompt"]


@pytest.mark.asyncio
async def test_compose_final_handles_llm_none(monkeypatch) -> None:
    monkeypatch.setattr(gn, "async_chat_completion", AsyncMock(return_value=None))
    monkeypatch.setattr(gn, "get_async_vision_client", lambda: MagicMock())
    out = await gn.compose_final(
        {
            "intent": "STATUS",
            "user_query": "?",
            "target_label": "T",
            "image_base64": None,
            "alarm_fragments": [],
            "topo": {},
        }
    )
    assert "请稍后" in out["answer"]
