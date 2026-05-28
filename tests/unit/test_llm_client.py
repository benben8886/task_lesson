from __future__ import annotations

import pytest

from hqh.services.llm_client import remove_think_content


@pytest.mark.parametrize(
    "text,expected",
    [
        ("普通回答", "普通回答"),
        ("<think>思考</think>结果", "结果"),
        ("<think>多行\n思考</think>\n最终答案", "最终答案"),
        ("无 think 内容", "无 think 内容"),
        ("", ""),
        (None, ""),
    ],
)
def test_remove_think_content(text: str | None, expected: str) -> None:
    assert remove_think_content(text) == expected
