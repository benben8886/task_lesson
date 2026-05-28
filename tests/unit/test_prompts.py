from __future__ import annotations

from hqh.domain.prompts import (
    build_chitchat_system_prompt,
    build_identify_prompt,
    build_multimodal_prompt,
    build_process_prompt_no_kb,
    build_process_prompt_with_kb,
    build_status_prompt,
    build_text_diagnosis_prompt,
)


def test_identify_prompt_contains_label_and_query() -> None:
    p = build_identify_prompt("这是什么？", "破碎机A1", "OCR匹配")
    assert "这是什么？" in p
    assert "破碎机A1" in p
    assert "OCR匹配" in p


def test_status_prompt_no_data_branch() -> None:
    p = build_status_prompt("最近一小时", "破碎机A1", "实时", "", has_context=False)
    assert "暂无相关告警或运行记录" in p


def test_status_prompt_with_data() -> None:
    p = build_status_prompt(
        "最近一小时", "破碎机A1", "10:00-11:00", "[10:30] alarm: 过载", has_context=True
    )
    assert "过载" in p
    assert "暂无相关告警或运行记录" not in p


def test_text_diagnosis_prompt_branches() -> None:
    p_empty = build_text_diagnosis_prompt(
        user_query="为什么报警？",
        target_label="未知设备",
        time_desc="实时",
        context_data="",
        manual_doc="",
        has_context=False,
        has_manual=False,
    )
    assert "暂无相关告警或运行记录" in p_empty
    assert "暂无对应手册或资料" in p_empty


def test_multimodal_prompt_includes_topology_names() -> None:
    p = build_multimodal_prompt(
        user_query="设备故障",
        target_label="破碎机A1",
        match_reason="编号命中",
        visual_status="冒烟",
        ocr_text="A1-001",
        time_desc="实时",
        context_data="",
        manual_doc="",
        topo={"upstream": [{"id": "1", "name": "皮带U"}], "downstream": [{"id": "2", "name": "皮带D"}]},
        has_context=False,
        has_manual=False,
    )
    assert "皮带U" in p
    assert "皮带D" in p


def test_multimodal_prompt_no_topology_fallback() -> None:
    p = build_multimodal_prompt(
        user_query="x",
        target_label="x",
        match_reason="x",
        visual_status="x",
        ocr_text="x",
        time_desc="x",
        context_data="",
        manual_doc="",
        topo={},
        has_context=False,
        has_manual=False,
    )
    assert "无关联" in p


def test_chitchat_system_prompt_role() -> None:
    p = build_chitchat_system_prompt()
    assert "煤小智" in p
    assert "报告格式" in p


def test_process_prompt_with_kb_embeds_content() -> None:
    p = build_process_prompt_with_kb("跳汰机原理？", "知识内容片段")
    assert "知识内容片段" in p
    assert "跳汰机原理？" in p


def test_process_prompt_no_kb_warns_user() -> None:
    p = build_process_prompt_no_kb("跳汰机原理？")
    assert "暂无相关资料" in p
