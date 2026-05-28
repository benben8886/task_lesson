"""自然语言时间区间抽取。"""
from __future__ import annotations

import json
from datetime import datetime

from openai import AsyncOpenAI, OpenAI

from hqh.core.logging import get_logger

logger = get_logger(__name__)


def _build_prompt(query: str) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""
    当前系统时间: {now_str}
    用户问题: "{query}"
    任务：提取查询的【起始时间】和【结束时间】。
    规则：
    1. "过去1小时": Start=当前-1h, End=当前
    2. "2025-12-29 21:00 至 22:00": Start=2025-12-29 21:00:00, End=2025-12-29 22:00:00
    3. "昨天": Start=昨天00:00:00, End=昨天23:59:59

    输出JSON格式: {{"start": "YYYY-MM-DD HH:MM:SS", "end": "YYYY-MM-DD HH:MM:SS"}}
    如果某一项没有提及，对应值填 "NONE"。不要输出多余文字。
    """


def _parse(content: str | None) -> tuple[str | None, str | None]:
    if not content:
        return None, None
    cleaned = content.strip().replace("```json", "").replace("```", "").strip()
    data = json.loads(cleaned)
    s, e = data.get("start"), data.get("end")
    start_t = s if s and "NONE" not in s and len(s) > 10 else None
    end_t = e if e and "NONE" not in e and len(e) > 10 else None
    return start_t, end_t


class TimeExtractor:
    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    def extract_time_range(self, query: str) -> tuple[str | None, str | None]:
        try:
            res = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": _build_prompt(query)}],
                temperature=0.1,
                max_tokens=100,
            )
            return _parse(res.choices[0].message.content)
        except Exception as exc:
            logger.warning("时间解析失败: %s", exc)
            return None, None


class AsyncTimeExtractor:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    async def aextract_time_range(self, query: str) -> tuple[str | None, str | None]:
        try:
            res = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": _build_prompt(query)}],
                temperature=0.1,
                max_tokens=100,
            )
            return _parse(res.choices[0].message.content)
        except Exception as exc:
            logger.warning("时间解析失败(async): %s", exc)
            return None, None
