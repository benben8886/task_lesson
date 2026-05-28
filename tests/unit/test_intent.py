from __future__ import annotations

from unittest.mock import MagicMock

from hqh.domain.intent import IntentRouter


def _client_returning(content: str) -> MagicMock:
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )
    return client


def test_classify_returns_valid_intent() -> None:
    router = IntentRouter(_client_returning("PROCESS"), "model")
    assert router.classify("跳汰机的原理是什么") == "PROCESS"


def test_classify_takes_first_token() -> None:
    router = IntentRouter(_client_returning("STATUS  其他文字"), "model")
    assert router.classify("最近告警") == "STATUS"


def test_classify_unknown_label_fallback_to_diagnosis() -> None:
    router = IntentRouter(_client_returning("UNKNOWN"), "model")
    assert router.classify("xxx") == "DIAGNOSIS"


def test_classify_exception_fallback() -> None:
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    router = IntentRouter(client, "model")
    assert router.classify("xxx") == "DIAGNOSIS"


def test_classify_empty_query() -> None:
    router = IntentRouter(MagicMock(), "model")
    assert router.classify("") == "DIAGNOSIS"
