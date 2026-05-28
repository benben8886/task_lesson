"""路由函数：纯函数式分流逻辑。"""
from __future__ import annotations

from langgraph.constants import END
from langgraph.types import Send

from hqh.domain.graph.routing import (
    _dispatch_fetches,
    route_after_compose,
    route_after_intent,
    route_after_link,
)


def test_chitchat_no_image_goes_to_chitchat_leaf() -> None:
    assert route_after_intent({"intent": "CHITCHAT", "image_base64": None}) == "compose_chitchat"


def test_process_no_image_goes_to_process_leaf() -> None:
    assert (
        route_after_intent({"intent": "PROCESS", "image_base64": None})
        == "compose_process_qa"
    )


def test_status_dispatches_time_extract() -> None:
    res = route_after_intent({"intent": "STATUS", "image_base64": None})
    assert isinstance(res, list)
    assert any(s.node == "extract_time" for s in res)
    assert not any(s.node == "analyze_vision" for s in res)


def test_with_image_dispatches_time_and_vision() -> None:
    res = route_after_intent({"intent": "DIAGNOSIS", "image_base64": "xx"})
    assert isinstance(res, list)
    node_names = {s.node for s in res}
    assert "extract_time" in node_names
    assert "analyze_vision" in node_names


def test_identify_no_image_goes_directly_to_link_entity() -> None:
    res = route_after_intent({"intent": "IDENTIFY", "image_base64": None})
    assert isinstance(res, list)
    assert any(s.node == "link_entity" for s in res)


def test_route_after_link_short_circuits_when_answer_present() -> None:
    assert route_after_link({"answer": "已经短答完了"}) == "compose_final"


def test_route_after_link_unidentified_goes_to_compose() -> None:
    assert route_after_link({"is_identified": False, "intent": "STATUS"}) == "compose_final"


def test_route_after_link_identified_identify_goes_to_compose() -> None:
    # IDENTIFY 已识别也不取数，直接生成短答
    assert (
        route_after_link({"is_identified": True, "intent": "IDENTIFY"})
        == "compose_final"
    )


def test_route_after_link_identified_status_dispatches_self_only_when_no_topo() -> None:
    state = {
        "is_identified": True,
        "intent": "STATUS",
        "target_label": "T1",
        "target_code": "C1",
        "topo": {},
        "start_time": None,
        "end_time": None,
    }
    res = route_after_link(state)
    assert isinstance(res, list)
    assert len(res) == 1
    assert res[0].node == "fetch_alarm"
    assert res[0].arg["role"] == "self"


def test_dispatch_fetches_diagnosis_with_topo_includes_manual_and_neighbors() -> None:
    state = {
        "is_identified": True,
        "intent": "DIAGNOSIS",
        "target_label": "T1",
        "target_code": "C1",
        "topo": {
            "upstream": [{"id": "u1", "name": "U1"}],
            "downstream": [{"id": "d1", "name": "D1"}, {"id": "d2", "name": "D2"}],
        },
        "start_time": "2026-05-19 09:00:00",
        "end_time": "2026-05-19 10:00:00",
    }
    sends = _dispatch_fetches(state)
    nodes = [s.node for s in sends]
    assert nodes.count("fetch_alarm") == 4  # self + 1 up + 2 down
    assert nodes.count("fetch_manual") == 1
    roles = [s.arg.get("role") for s in sends if s.node == "fetch_alarm"]
    assert "self" in roles
    assert roles.count("upstream") == 1
    assert roles.count("downstream") == 2


def test_dispatch_fetches_status_excludes_manual() -> None:
    state = {
        "is_identified": True,
        "intent": "STATUS",
        "target_label": "T",
        "target_code": "C",
        "topo": {"upstream": [], "downstream": [{"id": "d", "name": "D"}]},
    }
    sends = _dispatch_fetches(state)
    assert not any(s.node == "fetch_manual" for s in sends)
    assert sum(1 for s in sends if s.node == "fetch_alarm") == 2


def test_route_after_compose_returns_end() -> None:
    assert route_after_compose({}) == END


def test_send_payload_is_dict() -> None:
    """Send 第二参数必须是 dict（fetch_alarm 节点期待 FetchAlarmInput）。"""
    state = {
        "is_identified": True,
        "intent": "STATUS",
        "target_label": "T",
        "target_code": None,
        "topo": {},
    }
    sends = _dispatch_fetches(state)
    for s in sends:
        assert isinstance(s.arg, dict)
        if s.node == "fetch_alarm":
            assert isinstance(s, Send)
            assert "role" in s.arg
            assert "device_name" in s.arg
