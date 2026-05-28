"""LangGraph 拓扑装配：纯拼装，无运行时副作用。

入口：build_graph(checkpointer) -> CompiledGraph
"""
from __future__ import annotations

from typing import Any

from langgraph.constants import END, START
from langgraph.graph import StateGraph

from hqh.domain.graph.nodes import (
    analyze_vision,
    classify_intent,
    compose_chitchat,
    compose_final,
    compose_process_qa,
    extract_time,
    fetch_alarm,
    fetch_manual,
    link_entity,
)
from hqh.domain.graph.routing import route_after_intent, route_after_link
from hqh.domain.graph.state import AgentState


def build_graph(checkpointer: Any | None = None):
    """构造并编译 LangGraph。

    Args:
        checkpointer: 任何符合 LangGraph BaseCheckpointSaver 接口的实例
                      （AsyncSqliteSaver / InMemorySaver 等）。允许 None 以便压测时跳过。
    """
    g: StateGraph = StateGraph(AgentState)

    # 节点
    g.add_node("classify_intent", classify_intent)
    g.add_node("extract_time", extract_time)
    g.add_node("analyze_vision", analyze_vision)
    g.add_node("link_entity", link_entity)
    g.add_node("fetch_alarm", fetch_alarm)
    g.add_node("fetch_manual", fetch_manual)
    g.add_node("compose_chitchat", compose_chitchat)
    g.add_node("compose_process_qa", compose_process_qa)
    g.add_node("compose_final", compose_final)

    # START → classify_intent
    g.add_edge(START, "classify_intent")

    # classify_intent → 条件分发（CHITCHAT / PROCESS 直达叶节点；其他扇出 time + vision）
    g.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        # 列出所有可能的目标节点，便于静态分析与可视化
        ["compose_chitchat", "compose_process_qa", "extract_time", "analyze_vision", "link_entity"],
    )

    # extract_time / analyze_vision 都汇聚到 link_entity（同 super-step 自动 join）
    g.add_edge("extract_time", "link_entity")
    g.add_edge("analyze_vision", "link_entity")

    # link_entity → 取数动态扇出 or 直达 compose_final
    g.add_conditional_edges(
        "link_entity",
        route_after_link,
        ["fetch_alarm", "fetch_manual", "compose_final"],
    )

    # fetch_alarm × N + fetch_manual 都汇聚到 compose_final
    g.add_edge("fetch_alarm", "compose_final")
    g.add_edge("fetch_manual", "compose_final")

    # 叶节点收尾
    g.add_edge("compose_chitchat", END)
    g.add_edge("compose_process_qa", END)
    g.add_edge("compose_final", END)

    if checkpointer is not None:
        return g.compile(checkpointer=checkpointer)
    return g.compile()
