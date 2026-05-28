"""意图分类器。"""
from __future__ import annotations

from openai import AsyncOpenAI, OpenAI

from hqh.core.logging import get_logger

logger = get_logger(__name__)


_SYSTEM_PROMPT = """你是一个选煤厂智能助手的意图分类器。
请将用户输入分类为以下意图之一，只输出标签，不要解释：

- CHITCHAT   : 日常问候、闲聊、无关业务的对话（如"你好""谢谢""你是谁"）
- IDENTIFY   : 询问设备身份、名称、型号
- STATUS     : 询问设备运行状态、历史数据、告警记录
- DIAGNOSIS  : 设备故障、异常、报警、维修、排查
- PROCESS    : 选煤工艺知识、流程原理、参数标准、操作规程（不涉及具体设备数据）

只输出标签，例如：PROCESS"""


class IntentRouter:
    """五分类意图识别：CHITCHAT/IDENTIFY/STATUS/DIAGNOSIS/PROCESS。"""

    VALID_INTENTS = frozenset({"CHITCHAT", "IDENTIFY", "STATUS", "DIAGNOSIS", "PROCESS"})

    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    def classify(self, query: str) -> str:
        if not query:
            return "DIAGNOSIS"
        try:
            res = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.1,
                max_tokens=15,
            )
            content = (res.choices[0].message.content or "").strip().upper()
            label = content.split()[0] if content.split() else "DIAGNOSIS"
            return label if label in self.VALID_INTENTS else "DIAGNOSIS"
        except Exception as exc:
            logger.error("意图识别失败: %s", exc)
            return "DIAGNOSIS"


class AsyncIntentRouter:
    """异步版意图分类器。沿用同一份 prompt，调用 AsyncOpenAI。"""

    VALID_INTENTS = IntentRouter.VALID_INTENTS

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    async def aclassify(self, query: str) -> str:
        if not query:
            return "DIAGNOSIS"
        try:
            res = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.1,
                max_tokens=15,
            )
            content = (res.choices[0].message.content or "").strip().upper()
            label = content.split()[0] if content.split() else "DIAGNOSIS"
            return label if label in self.VALID_INTENTS else "DIAGNOSIS"
        except Exception as exc:
            logger.error("意图识别失败(async): %s", exc)
            return "DIAGNOSIS"
