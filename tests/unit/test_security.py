from __future__ import annotations

from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from hqh.core.security import require_api_key


def _build_app() -> TestClient:
    app = FastAPI()

    @app.get("/secure")
    def secure(key: str = Depends(require_api_key)) -> dict:
        return {"key": key}

    return TestClient(app)


def test_missing_api_key_returns_401(monkeypatch) -> None:
    monkeypatch.setenv("HQH_API_KEYS", "alpha,beta")
    from hqh.core.config import get_settings

    get_settings.cache_clear()
    client = _build_app()
    r = client.get("/secure")
    assert r.status_code == 401
    assert r.json()["detail"] == "缺少 API-KEY 请求头"


def test_invalid_api_key_returns_403(monkeypatch) -> None:
    monkeypatch.setenv("HQH_API_KEYS", "alpha,beta")
    from hqh.core.config import get_settings

    get_settings.cache_clear()
    client = _build_app()
    r = client.get("/secure", headers={"API-KEY": "gamma"})
    assert r.status_code == 403


def test_valid_api_key_passes(monkeypatch) -> None:
    monkeypatch.setenv("HQH_API_KEYS", "alpha,beta")
    from hqh.core.config import get_settings

    get_settings.cache_clear()
    client = _build_app()
    r = client.get("/secure", headers={"API-KEY": "alpha"})
    assert r.status_code == 200
    assert r.json() == {"key": "alpha"}


def test_dev_env_allows_empty_whitelist(monkeypatch) -> None:
    monkeypatch.setenv("HQH_API_KEYS", "")
    monkeypatch.setenv("HQH_ENV", "dev")
    from hqh.core.config import get_settings

    get_settings.cache_clear()
    client = _build_app()
    r = client.get("/secure")
    assert r.status_code == 200
    assert r.json()["key"] == "anonymous-dev"


def test_non_dev_env_empty_whitelist_500(monkeypatch) -> None:
    monkeypatch.setenv("HQH_API_KEYS", "")
    monkeypatch.setenv("HQH_ENV", "prod")
    from hqh.core.config import get_settings

    get_settings.cache_clear()
    client = _build_app()
    r = client.get("/secure", headers={"API-KEY": "anything"})
    assert r.status_code == 500
