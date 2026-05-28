"""LangGraph 节点：全部 async，单参 state → 偏移 dict。

可单独单测（无需编译整图）：构造 fake state 调用即可。
"""
from __future__ import annotations

import json
import re

from hqh.core.config import get_settings
from hqh.core.logging import get_logger
from hqh.core.metrics import intent_classified_total, kb_hits_total
from hqh.domain.graph.state import AgentState, FetchAlarmInput
from hqh.domain.intent import AsyncIntentRouter
from hqh.domain.prompts import (
    build_chitchat_system_prompt,
    build_identify_prompt,
    build_multimodal_prompt,
    build_process_prompt_no_kb,
    build_process_prompt_with_kb,
    build_status_prompt,
    build_text_diagnosis_prompt,
)
from hqh.domain.time_range import AsyncTimeExtractor
from hqh.schemas.messages import VisualInfo
from hqh.services import sql_tool
from hqh.services.graph_rag import IndustrialGraphRAG
from hqh.services.llm_client import (
    get_async_text_client,
    get_async_vision_client,
    remove_think_content,
)
from hqh.services.llm_resilience import async_chat_completion
from hqh.services.manual_rag import LocalKnowledgeGraph

logger = get_logger(__name__)

_STOPWORDS = frozenset(
    {"什么", "怎么", "如何", "是否", "可以", "请问", "问题", "情况", "时候", "进行", "需要"}
)

# ---------------------------------------------------------------------------
# 单例知识资产：图谱、手册映射都很小（内存 dict），首次访问加载，避免每次请求重读
# ---------------------------------------------------------------------------
_kg: IndustrialGraphRAG | None = None
_kb: LocalKnowledgeGraph | None = None


def get_kg() -> IndustrialGraphRAG:
    global _kg
    if _kg is None:
        _kg = IndustrialGraphRAG()
    return _kg


def get_kb() -> LocalKnowledgeGraph:
    global _kb
    if _kb is None:
        _kb = LocalKnowledgeGraph()
    return _kb


# ---------------------------------------------------------------------------
# classify_intent —— 入口节点，顺带清洗 per-turn scratch（同 thread_id 复用时）
# ---------------------------------------------------------------------------
async def classify_intent(state: AgentState) -> dict:
    settings = get_settings()
    router = AsyncIntentRouter(get_async_vision_client(), settings.vision_model)
    intent = await router.aclassify(state.get("user_query", ""))
    intent_classified_total.labels(intent=intent).inc()
    logger.info("[Intent] %s", intent)
    # 清洗一遍 per-turn scratch（同 session_id 多轮时避免脏数据）
    return {
        "intent": intent,
        "start_time": None,
        "end_time": None,
        "visual": None,
        "target_id": None,
        "target_label": "未知设备",
        "target_code": None,
        "match_reason": "无",
        "is_identified": False,
        "topo": {},
        "alarm_fragments": [],  # 注意：这是 reducer 字段，写入会被 add 合并
        "manual_doc": "",
        "answer": "",
    }


# ---------------------------------------------------------------------------
# extract_time —— 仅 STATUS/DIAGNOSIS 需要
# ---------------------------------------------------------------------------
async def extract_time(state: AgentState) -> dict:
    settings = get_settings()
    extractor = AsyncTimeExtractor(get_async_vision_client(), settings.vision_model)
    start_t, end_t = await extractor.aextract_time_range(state.get("user_query", ""))
    if start_t:
        msg = f"{start_t} 至 {end_t}" if end_t else f"{start_t} 至今"
        logger.info("[Time] %s", msg)
    return {"start_time": start_t, "end_time": end_t}


# ---------------------------------------------------------------------------
# analyze_vision —— 仅在有 image 时触发
# ---------------------------------------------------------------------------
async def analyze_vision(state: AgentState) -> dict:
    image_b64 = state.get("image_base64")
    if not image_b64:
        return {"visual": None}
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]

    system_prompt = (
        "你是一个选煤厂工业专家。请分析图片并严格按照以下 JSON 格式输出：\n"
        '{\n  "is_industrial": true/false,\n'
        '  "ocr_text": "读取设备上的编号或文字，如果没有则留空",\n'
        '  "device_category": "设备类型。如果 is_industrial 为 true，填设备名；'
        '如果为 false，填主要物体名称",\n'
        '  "status": "状态描述"\n}'
    )
    settings = get_settings()
    res = await async_chat_completion(
        get_async_vision_client(),
        purpose="vision",
        model=settings.vision_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请仔细甄别这张图片的内容。"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            },
        ],
        temperature=0.1,
        max_tokens=512,
    )
    if res is None:
        return {
            "visual": VisualInfo(
                is_industrial=False, ocr_text="", device_category="", status="视觉服务不可用"
            )
        }
    content = (res.choices[0].message.content or "").replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        logger.warning("视觉模型未返回标准 JSON，回退处理")
        return {
            "visual": VisualInfo(
                is_industrial=False, ocr_text="", device_category="未知物体", status=content
            )
        }
    if "is_industrial" not in data:
        cat = data.get("device_category", "")
        data["is_industrial"] = bool(cat and cat not in ["无", "未知", "猫", "狗", "风景"])
    return {"visual": VisualInfo(**{k: data.get(k, "") for k in VisualInfo.model_fields.keys()})}


# ---------------------------------------------------------------------------
# link_entity —— 视觉 + 文本融合，找设备节点
# ---------------------------------------------------------------------------
async def link_entity(state: AgentState) -> dict:
    visual = state.get("visual")
    ocr_text = visual.ocr_text.strip() if visual else ""
    keyword = visual.device_category.strip() if visual else ""
    user_query = state.get("user_query", "")
    image_present = bool(state.get("image_base64"))

    # 非工业图片：直接给短答，跳过取数
    if visual is not None and not visual.is_industrial:
        msg = (
            f"我注意到这张图片里似乎是【{visual.device_category or '非工业物体'}】"
            f"（{visual.status}），但这并不属于选煤厂的生产设备。"
            "请您拍摄皮带、电机、泵等设备照片，我将为您提供专业诊断。"
        )
        return {"answer": msg, "is_identified": False}

    kg = get_kg()
    search_text = ocr_text or user_query
    candidates = kg.find_node_smart(search_text, keyword)

    if candidates:
        target_id, target_label, target_code = candidates[0]
        match_reason = target_code or "匹配"
        topo = kg.get_topology_context(target_id)
        kb_hits_total.labels(source="graph", hit="yes").inc()
        return {
            "target_id": target_id,
            "target_label": target_label,
            "target_code": target_code,
            "match_reason": match_reason,
            "is_identified": True,
            "topo": topo,
        }

    kb_hits_total.labels(source="graph", hit="no").inc()
    # 有图但 OCR 空 + 仅视觉关键词：让用户补位置
    if image_present and keyword and not ocr_text:
        return {
            "answer": (
                f"我识别这可能是一台【{keyword}】，但在设备台账中未找到匹配的编号。"
                "请问这是哪个具体位置的设备？"
            ),
            "is_identified": False,
            "match_reason": "纯视觉识别",
            "target_label": f"通用{keyword}",
        }

    return {
        "is_identified": False,
        "match_reason": "文本分析" if not image_present else "无匹配",
    }


# ---------------------------------------------------------------------------
# fetch_alarm —— 由 Send 动态分发，state 即 FetchAlarmInput
# ---------------------------------------------------------------------------
async def fetch_alarm(state: FetchAlarmInput) -> dict:
    role = state.get("role", "self")
    device_name = state.get("device_name", "")
    text = await sql_tool.get_device_status(
        device_name,
        state.get("device_code"),
        state.get("start_time"),
        state.get("end_time"),
    )
    return {
        "alarm_fragments": [
            {"role": role, "device": device_name, "text": text},
        ]
    }


# ---------------------------------------------------------------------------
# fetch_manual —— 由 Send 触发（仅 DIAGNOSIS 且已识别）
# ---------------------------------------------------------------------------
async def fetch_manual(state: AgentState) -> dict:
    target_id = state.get("target_id")
    if not target_id:
        return {"manual_doc": ""}
    kb = get_kb()
    doc = kb.get_manual_content(target_id)
    kb_hits_total.labels(source="manual", hit="yes" if doc else "no").inc()
    return {"manual_doc": doc}


# ---------------------------------------------------------------------------
# compose_chitchat / compose_process_qa —— 终端叶节点
# ---------------------------------------------------------------------------
async def compose_chitchat(state: AgentState) -> dict:
    settings = get_settings()
    res = await async_chat_completion(
        get_async_vision_client(),
        purpose="chitchat",
        model=settings.vision_model,
        messages=[
            {"role": "system", "content": build_chitchat_system_prompt()},
            {"role": "user", "content": state.get("user_query", "")},
        ],
        temperature=0.7,
        max_tokens=200,
    )
    if res is None:
        return {
            "answer": (
                "您好！我是选煤厂智能助手，可以帮您查询设备状态、诊断故障或了解工艺知识，"
                "请问有什么需要？"
            )
        }
    return {"answer": remove_think_content(res.choices[0].message.content)}


async def compose_process_qa(state: AgentState) -> dict:
    settings = get_settings()
    query = state.get("user_query", "")
    keywords = [
        kw for kw in re.findall(r"[一-鿿]{2,}", query) if kw not in _STOPWORDS
    ]
    logger.info("[Process] keywords=%s", keywords)
    # 语义检索优先，关键词兜底（详见 LocalKnowledgeGraph.search）
    kb_content = get_kb().search(query, keywords=keywords) if query else ""
    kb_hits_total.labels(source="process_hybrid", hit="yes" if kb_content else "no").inc()
    prompt = (
        build_process_prompt_with_kb(query, kb_content)
        if kb_content
        else build_process_prompt_no_kb(query)
    )
    res = await async_chat_completion(
        get_async_vision_client(),
        purpose="process",
        model=settings.vision_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=800,
    )
    if res is None:
        return {"answer": "工艺查询服务暂时不可用，请稍后再试。"}
    return {"answer": remove_think_content(res.choices[0].message.content)}


# ---------------------------------------------------------------------------
# compose_final —— 设备链路终态：组 prompt + 生成
# ---------------------------------------------------------------------------
def _build_context_data(fragments: list[dict], target_label: str) -> str:
    """将 alarm_fragments 分桶拼成 prompt 用的 context_data 文本。"""
    if not fragments:
        return ""
    self_lines, up_lines, down_lines = [], [], []
    for f in fragments:
        role = f.get("role")
        device = f.get("device") or "未知"
        text = f.get("text") or "（无数据）"
        if role == "self":
            self_lines.append(f"\n【本机数据 ({device})】:\n{text}\n")
        elif role == "upstream":
            up_lines.append(f"{device}: {text}")
        elif role == "downstream":
            down_lines.append(f"{device}: {text}")
    parts: list[str] = []
    if self_lines:
        parts.append("".join(self_lines))
    elif fragments:
        # 没有 self 但有别的：补一行注释，避免 has_context 误判
        parts.append(f"\n【本机数据 ({target_label})】:\n（无数据）\n")
    if down_lines:
        parts.append("\n【下游关联】:\n" + "\n".join(down_lines) + "\n")
    if up_lines:
        parts.append("\n【上游关联】:\n" + "\n".join(up_lines) + "\n")
    return "".join(parts)


async def compose_final(state: AgentState) -> dict:
    # 如果上游已经写了 answer（非工业图片 / 请补位置 / link_entity 直接短答），直接放行
    existing = state.get("answer")
    if existing:
        return {"answer": existing}

    intent = state.get("intent", "DIAGNOSIS")
    user_query = state.get("user_query", "")
    target_label = state.get("target_label", "未知设备")
    match_reason = state.get("match_reason", "无")
    image_present = bool(state.get("image_base64"))
    visual = state.get("visual")
    ocr_text = visual.ocr_text if visual else ""
    visual_status = visual.status if visual else ("无图片输入" if not image_present else "")
    start_time = state.get("start_time")
    end_time = state.get("end_time")
    time_desc = f"{start_time} 至 {end_time}" if start_time else "实时"
    topo = state.get("topo", {}) or {}

    fragments = state.get("alarm_fragments", []) or []
    context_data = _build_context_data(fragments, target_label)
    has_context = bool(
        context_data.strip().replace("（无数据）", "").replace("\n", "")
    )
    manual_doc = state.get("manual_doc", "") or ""
    has_manual = bool(manual_doc.strip())

    if image_present:
        prompt = build_multimodal_prompt(
            user_query=user_query,
            target_label=target_label,
            match_reason=match_reason,
            visual_status=visual_status,
            ocr_text=ocr_text,
            time_desc=time_desc,
            context_data=context_data,
            manual_doc=manual_doc,
            topo=topo,
            has_context=has_context,
            has_manual=has_manual,
        )
    elif intent == "IDENTIFY":
        prompt = build_identify_prompt(user_query, target_label, match_reason)
    elif intent == "STATUS":
        prompt = build_status_prompt(
            user_query, target_label, time_desc, context_data, has_context
        )
    else:
        prompt = build_text_diagnosis_prompt(
            user_query=user_query,
            target_label=target_label,
            time_desc=time_desc,
            context_data=context_data,
            manual_doc=manual_doc,
            has_context=has_context,
            has_manual=has_manual,
        )

    settings = get_settings()
    res = await async_chat_completion(
        get_async_vision_client(),
        purpose="qa",
        model=settings.vision_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    if res is None:
        return {"answer": "系统生成回答时发生错误，请稍后重试。"}
    return {"answer": remove_think_content(res.choices[0].message.content)}
