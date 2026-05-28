"""LangGraph 状态定义。

使用 TypedDict(total=False) 以支持节点偏移更新；并行写同一 key 通过
Annotated[..., operator.add] reducer 合并。
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from hqh.schemas.messages import Intent, VisualInfo

Role = Literal["self", "upstream", "downstream"]


class AlarmFragment(TypedDict):
    role: Role
    device: str
    text: str


class FetchAlarmInput(TypedDict, total=False):
    """fetch_alarm 节点通过 Send.payload 收到的逐设备入参。"""

    role: Role
    device_name: str
    device_code: str | None
    start_time: str | None
    end_time: str | None
    # 携带共享 query 上下文以便指标/日志
    user_query: str


class AgentState(TypedDict, total=False):
    # ---- 输入 ----
    user_query: str
    image_base64: str | None
    request_id: str
    session_id: str | None

    # ---- 派生 ----
    intent: Intent
    start_time: str | None
    end_time: str | None
    visual: VisualInfo | None
    target_id: str | None
    target_label: str
    target_code: str | None
    match_reason: str
    is_identified: bool
    topo: dict  # {"upstream":[{"id","name"}], "downstream":[...]}

    # ---- 取数（并行写）----
    alarm_fragments: Annotated[list[AlarmFragment], operator.add]
    manual_doc: str

    # ---- 输出 ----
    answer: str


# 用于 classify_intent 节点首行清洗的 per-turn scratch keys
PER_TURN_SCRATCH: tuple[str, ...] = (
    "intent",
    "start_time",
    "end_time",
    "visual",
    "target_id",
    "target_label",
    "target_code",
    "match_reason",
    "is_identified",
    "topo",
    "manual_doc",
    "answer",
)
