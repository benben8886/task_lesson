"""四套差异化 Prompt 模板。

后续 P1 会迁移到 Jinja2 + Langfuse；当前保留为纯函数以便测试与替换。
"""
from __future__ import annotations


def build_multimodal_prompt(
    *,
    user_query: str,
    target_label: str,
    match_reason: str,
    visual_status: str,
    ocr_text: str,
    time_desc: str,
    context_data: str,
    manual_doc: str,
    topo: dict,
    has_context: bool,
    has_manual: bool,
) -> str:
    upstream_name = (
        topo.get("upstream", [{"name": "无"}])[0]["name"] if topo.get("upstream") else "无关联"
    )
    downstream_name = (
        topo.get("downstream", [{"name": "无"}])[0]["name"] if topo.get("downstream") else "无关联"
    )
    ctx = context_data if has_context else "暂无告警/运行记录"
    manual = manual_doc[:1500] if has_manual else "暂无对应手册"
    return f"""你是选煤厂高级智能顾问。请基于多模态证据进行【全链路联动分析】，生成结构清晰的诊断报告。

【严格约束】：
- 只能基于下方提供的"视觉证据"和"运行数据"作答
- 如果某项数据为空或"（无数据）"，该部分写"暂无数据，无法判断"，不得推测
- 不得凭经验补充知识库和数据中没有的内容

【用户问题】: "{user_query}"
【视觉证据】: 设备: {target_label} ({match_reason}), 状态: {visual_status}, OCR: {ocr_text}
【运行数据 ({time_desc})】: {ctx}
【维修知识库】: {manual}

请按以下 Markdown 格式输出（标题不可更改）：

## 1. 🔍 现象确认
- **核心结论**: [一句话概括，如数据不足请说明]
- **视觉分析**: [基于图像的分析]
- **数据分析**: [基于运行数据的分析，无数据则注明]

## 2. 🔗 联动溯源
- **上游 ({upstream_name})**: [分析或"无数据"]
- **下游 ({downstream_name})**: [分析或"无数据"]
- **综合推断**: [基于已有证据的推断]

## 3. 🛠️ 解决方案建议
- **紧急措施**: [操作建议，知识库无记录时注明"建议联系专业维修人员"]
- **排查重点**: [排查部位]
- **长期建议**: [建议]
"""


def build_identify_prompt(user_query: str, target_label: str, match_reason: str) -> str:
    return f"""你是选煤厂智能助手。用户想了解某设备的基本信息。

【用户问题】: "{user_query}"
【识别到的设备】: {target_label}（匹配方式: {match_reason}）

请简洁地介绍该设备的名称、编号及基本用途（2-4句话），如果信息不足请直接说明，不要编造。"""


def build_status_prompt(
    user_query: str, target_label: str, time_desc: str, context_data: str, has_context: bool
) -> str:
    ctx = context_data if has_context else "暂无相关告警或运行记录"
    return f"""你是选煤厂智能助手，请根据以下数据回答用户的状态查询。

【严格约束】：只能基于下方数据作答，数据为空则回答"暂无该时段数据"，不得推测。

【用户问题】: "{user_query}"
【查询设备】: {target_label}
【运行数据 ({time_desc})】:
{ctx}

请直接给出数据摘要和简短结论（不要使用多级报告格式），如有告警需指出告警类型和时间。"""


def build_text_diagnosis_prompt(
    *,
    user_query: str,
    target_label: str,
    time_desc: str,
    context_data: str,
    manual_doc: str,
    has_context: bool,
    has_manual: bool,
) -> str:
    ctx = context_data if has_context else "暂无相关告警或运行记录"
    manual = manual_doc[:1500] if has_manual else "暂无对应手册或资料"
    return f"""你是选煤厂高级智能顾问，请根据以下信息回答用户的故障/诊断问题。

【严格约束】：
- 只能基于下方提供的"运行数据"和"知识库"作答
- 数据或知识库为空时，对应分析写"暂无数据/资料，无法判断"，不得推测或编造
- 如果信息不足以做出判断，请明确说明并建议用户补充信息

【用户问题】: "{user_query}"
【识别设备】: {target_label}
【运行数据 ({time_desc})】:
{ctx}
【知识库参考】:
{manual}

请按以下格式输出：

## 📊 数据分析
[基于运行数据的分析，无数据注明]

## 💡 诊断结论
[综合判断，信息不足时说明缺少哪些信息]

## ✅ 建议措施
[基于知识库的建议，知识库无记录时建议联系专业人员]
"""


def build_chitchat_system_prompt() -> str:
    return """你是选煤厂智能助手，名叫"煤小智"。
你的职责是辅助现场工人和技术人员，涵盖设备诊断、工艺查询、数据查看等。
现在用户在和你进行日常对话，请用自然、友好的语气回应，不要使用报告格式，控制在2-3句话以内。
如果用户询问你能做什么，简要介绍你的能力即可。"""


def build_process_prompt_with_kb(user_query: str, kb_content: str) -> str:
    return f"""你是选煤厂工艺专家助手。请严格根据以下【知识库内容】回答用户问题。

【重要约束】：
- 只能使用知识库中明确提到的内容作答
- 对于知识库未涉及的细节，用"知识库中未记录此内容"说明，不要推测
- 回答要专业、清晰，适当使用列表或分点说明

【知识库内容】：
{kb_content}

【用户问题】：{user_query}"""


def build_process_prompt_no_kb(user_query: str) -> str:
    return f"""你是选煤厂工艺专家助手。
用户问题："{user_query}"

本地知识库中未检索到与该问题直接相关的内容。
请按以下格式回复：
1. 明确告知用户当前知识库暂无相关资料
2. 如果该问题属于通用工业常识（如基本物理原理、通用设备原理），可给出简要说明并注明"以下为通用知识，请结合现场实际情况判断"
3. 建议用户联系工艺工程师或查阅相关规程"""
