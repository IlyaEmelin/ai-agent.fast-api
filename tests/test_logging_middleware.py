import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError, BadRequestError, RateLimitError

from src.app import app, get_llm_client, get_settings
from src.logging_config import configure_logging
from src.settings import Settings


def _make_settings() -> Settings:
    return Settings(
        openai_api_key="test-key",
        base_url="https://api.example.com/v1",
        default_model="gpt-4o-mini",
    )


def _read_last_log_entry(log_path: Path) -> dict:
    entries = [
        json.loads(line.strip())
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    http_entries = [
        entry for entry in entries if entry.get("logger") == "http"
    ]
    assert http_entries, "Записей логера 'http' не найдено"
    return http_entries[-1]


@pytest.mark.anyio
async def test_middleware_logs_chat_metrics(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "app.jsonl"
    configure_logging(log_path)

    class FakeLLMClient:
        async def create_chat_completion(self, **kwargs):
            return SimpleNamespace(
                model="gpt-4o-mini-2024-07-18",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Привет!")
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=12,
                    completion_tokens=8,
                    total_tokens=20,
                ),
            )

    app.dependency_overrides[get_settings] = _make_settings
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient()

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/chat",
                json={
                    "messages": [{"role": "user", "content": "Привет"}],
                },
                headers={"X-Forwarded-For": "10.10.0.1"},
            )

        assert response.status_code == 200
        entry = _read_last_log_entry(log_path)
        assert entry["event"] == "http_request_completed"
        assert entry["endpoint"] == "/chat"
        assert isinstance(entry["latency_ms"], float)
        assert entry["model"] == "gpt-4o-mini-2024-07-18"
        assert isinstance(entry["generation_speed"], float)
        assert entry["generation_speed"] > 0
        assert entry["prompt_tokens"] == 12
        assert entry["completion_tokens"] == 8
        assert entry["total_tokens"] == 20
        assert entry["status_code"] == 200
        assert entry["error_type"] is None
    finally:
        app.dependency_overrides.clear()
        configure_logging()


@pytest.mark.anyio
async def test_middleware_logs_error_type_and_non_chat_routes(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs" / "app.jsonl"
    configure_logging(log_path)

    class TimeoutLLMClient:
        async def create_chat_completion(self, **kwargs):
            request = httpx.Request("POST", "https://api.example.com/v1/chat")
            raise APITimeoutError(request=request)

    app.dependency_overrides[get_settings] = _make_settings
    app.dependency_overrides[get_llm_client] = lambda: TimeoutLLMClient()

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            health_entry = _read_last_log_entry(log_path)
            assert health_entry["endpoint"] == "/health"
            assert health_entry["status_code"] == 200
            assert health_entry["model"] is None
            assert health_entry["prompt_tokens"] is None
            assert health_entry["completion_tokens"] is None
            assert health_entry["total_tokens"] is None
            assert health_entry["generation_speed"] is None
            assert health_entry["error_type"] is None

            chat_resp = await client.post(
                "/chat",
                json={
                    "messages": [{"role": "user", "content": "Привет"}],
                },
                headers={"X-Forwarded-For": "10.10.0.2"},
            )
            assert chat_resp.status_code == 502
            chat_entry = _read_last_log_entry(log_path)
            assert chat_entry["endpoint"] == "/chat"
            assert chat_entry["status_code"] == 502
            assert chat_entry["model"] == "gpt-4o-mini"
            assert chat_entry["error_type"] == "timeout"
    finally:
        app.dependency_overrides.clear()
        configure_logging()



@pytest.mark.anyio
async def test_middleware_logs_rate_limit_context_exceeded_and_invalid_response(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs" / "app.jsonl"
    configure_logging(log_path)

    mode = "rate_limit"

    class SwitchLLMClient:
        async def create_chat_completion(self, **kwargs):
            request = httpx.Request("POST", "https://api.example.com/v1/chat")
            response = httpx.Response(400, request=request)
            if mode == "rate_limit":
                raise RateLimitError(
                    "Rate limit",
                    response=httpx.Response(429, request=request),
                    body=None,
                )
            if mode == "context_exceeded":
                err = BadRequestError(
                    "Context window exceeded",
                    response=response,
                    body={"error": {"code": "context_length_exceeded"}},
                )
                err.code = "context_length_exceeded"
                raise err
            return SimpleNamespace(
                model="gpt-4o-mini",
                choices=[],
                usage=None,
            )

    app.dependency_overrides[get_settings] = _make_settings
    app.dependency_overrides[get_llm_client] = lambda: SwitchLLMClient()

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            resp1 = await client.post(
                "/chat",
                json={"messages": [{"role": "user", "content": "1"}]},
                headers={"X-Forwarded-For": "10.10.0.3"},
            )
            assert resp1.status_code == 502
            assert _read_last_log_entry(log_path)["error_type"] == "rate_limit"

            mode = "context_exceeded"
            resp2 = await client.post(
                "/chat",
                json={"messages": [{"role": "user", "content": "2"}]},
                headers={"X-Forwarded-For": "10.10.0.4"},
            )
            assert resp2.status_code == 502
            assert (
                _read_last_log_entry(log_path)["error_type"]
                == "context_exceeded"
            )

            mode = "invalid_response"
            resp3 = await client.post(
                "/chat",
                json={"messages": [{"role": "user", "content": "3"}]},
                headers={"X-Forwarded-For": "10.10.0.5"},
            )
            assert resp3.status_code == 502
            assert (
                _read_last_log_entry(log_path)["error_type"]
                == "invalid_response"
            )

            not_found_resp = await client.get("/unknown-path")
            assert not_found_resp.status_code == 404
            not_found_entry = _read_last_log_entry(log_path)
            assert not_found_entry["endpoint"] == "/unknown-path"
            assert not_found_entry["status_code"] == 404
    finally:
        app.dependency_overrides.clear()
        configure_logging()


@pytest.mark.anyio
async def test_middleware_logs_rate_limit_on_http_429(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.rate_limit import get_limiter

    log_path = tmp_path / "logs" / "app.jsonl"
    configure_logging(log_path)

    monkeypatch.setenv("CHAT_RATE_LIMIT", "1/minute")
    get_settings.cache_clear()
    get_limiter().reset()

    class FakeLLMClient:
        async def create_chat_completion(self, **kwargs):
            return SimpleNamespace(
                model="gpt-4o-mini",
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content="OK"))
                ],
                usage=SimpleNamespace(
                    prompt_tokens=5,
                    completion_tokens=2,
                    total_tokens=7,
                ),
            )

    app.dependency_overrides[get_settings] = _make_settings
    app.dependency_overrides[get_llm_client] = lambda: FakeLLMClient()

    try:
        transport = httpx.ASGITransport(app=app, client=("10.20.0.1", 50000))
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            first = await client.post(
                "/chat",
                json={"messages": [{"role": "user", "content": "1"}]},
            )
            assert first.status_code == 200

            second = await client.post(
                "/chat",
                json={"messages": [{"role": "user", "content": "2"}]},
            )
            assert second.status_code == 429
            entry = _read_last_log_entry(log_path)
            assert entry["event"] == "http_request_completed"
            assert entry["status_code"] == 429
            assert entry["error_type"] == "rate_limit"
    finally:
        app.dependency_overrides.clear()
        get_limiter().reset()
        get_settings.cache_clear()
        configure_logging()
