"""LangGraph 条件边路由函数。

每个函数纯函数式：state → 字符串标签 或 list[Send]。可独立单测。
"""
from __future__ import annotations

from langgraph.constants import END
from langgraph.types import Send

from hqh.domain.graph.state import AgentState


def route_after_intent(state: AgentState) -> list[Send] | str:
    """根据意图与是否带图，决定走哪条分支。

    - 无图 CHITCHAT → compose_chitchat（叶节点）
    - 无图 PROCESS  → compose_process_qa（叶节点）
    - 其他（含所有带图请求） → 并行触发 extract_time + analyze_vision
    """
    intent = state.get("intent", "DIAGNOSIS")
    image_present = bool(state.get("image_base64"))

    if intent == "CHITCHAT" and not image_present:
        return "compose_chitchat"
    if intent == "PROCESS" and not image_present:
        return "compose_process_qa"

    sends: list[Send] = []
    # STATUS / DIAGNOSIS / IDENTIFY 都可能需要时间区间
    if intent in ("STATUS", "DIAGNOSIS") or image_present:
        sends.append(Send("extract_time", state))
    if image_present:
        sends.append(Send("analyze_vision", state))
    if not sends:
        # IDENTIFY 无图无时间：直接跳到 link_entity
        sends.append(Send("link_entity", state))
    return sends


def route_after_link(state: AgentState) -> list[Send] | str:
    """链接结果分流。

    - 已有 answer（非工业图片 / 请补位置已经短答完了）→ 直接走 compose_final 透传
    - 已识别 + STATUS/DIAGNOSIS → dispatch_fetches 动态扇出
    - 已识别 + IDENTIFY → 直接到 compose_final
    - 未识别 → 到 compose_final 走"无数据/无匹配"prompt
    """
    if state.get("answer"):
        return "compose_final"

    intent = state.get("intent", "DIAGNOSIS")
    if state.get("is_identified") and intent in ("STATUS", "DIAGNOSIS"):
        return _dispatch_fetches(state)
    return "compose_final"


def _dispatch_fetches(state: AgentState) -> list[Send]:
    """STATUS/DIAGNOSIS + 已识别：派发本机 + 上下游 SQL + 手册（仅 DIAGNOSIS）。"""
    intent = state.get("intent", "DIAGNOSIS")
    target_label = state.get("target_label", "未知设备")
    target_code = state.get("target_code")
    start_time = state.get("start_time")
    end_time = state.get("end_time")
    topo = state.get("topo", {}) or {}

    sends: list[Send] = [
        Send(
            "fetch_alarm",
            {
                "role": "self",
                "device_name": target_label,
                "device_code": target_code,
                "start_time": start_time,
                "end_time": end_time,
            },
        )
    ]
    for ds in topo.get("downstream", []) or []:
        sends.append(
            Send(
                "fetch_alarm",
                {
                    "role": "downstream",
                    "device_name": ds.get("name", ""),
                    "device_code": None,
                    "start_time": start_time,
                    "end_time": end_time,
                },
            )
        )
    for us in topo.get("upstream", []) or []:
        sends.append(
            Send(
                "fetch_alarm",
                {
                    "role": "upstream",
                    "device_name": us.get("name", ""),
                    "device_code": None,
                    "start_time": start_time,
                    "end_time": end_time,
                },
            )
        )
    if intent == "DIAGNOSIS":
        sends.append(Send("fetch_manual", state))
    return sends


def route_after_compose(state: AgentState) -> str:
    """所有 compose_* 都通往 END。保留这个函数仅为显式可读。"""
    return END
