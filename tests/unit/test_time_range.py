from __future__ import annotations

import json
from unittest.mock import MagicMock

from hqh.domain.time_range import TimeExtractor


def _client_returning(content: str) -> MagicMock:
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )
    return client


def test_extract_valid_range() -> None:
    payload = json.dumps({"start": "2026-05-12 00:00:00", "end": "2026-05-12 23:59:59"})
    extractor = TimeExtractor(_client_returning(payload), "m")
    s, e = extractor.extract_time_range("昨天")
    assert s == "2026-05-12 00:00:00"
    assert e == "2026-05-12 23:59:59"


def test_extract_none_values() -> None:
    payload = json.dumps({"start": "NONE", "end": "NONE"})
    extractor = TimeExtractor(_client_returning(payload), "m")
    assert extractor.extract_time_range("不涉及时间") == (None, None)


def test_extract_with_code_fence() -> None:
    payload = "```json\n" + json.dumps({"start": "2026-05-12 00:00:00", "end": "NONE"}) + "\n```"
    extractor = TimeExtractor(_client_returning(payload), "m")
    s, e = extractor.extract_time_range("自昨天起")
    assert s == "2026-05-12 00:00:00"
    assert e is None


def test_extract_exception_returns_none() -> None:
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    extractor = TimeExtractor(client, "m")
    assert extractor.extract_time_range("any") == (None, None)
