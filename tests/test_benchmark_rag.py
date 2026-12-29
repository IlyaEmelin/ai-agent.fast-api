import asyncio
from unittest.mock import patch

import httpx
import pytest

from scripts import benchmark_rag
from scripts.benchmark_rag import RequestResult, measure_request, print_results


def test_measure_request_returns_latency_and_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/rag/query"
        return httpx.Response(
            200,
            json={"answer": "ok", "sources": []},
        )

    async def run() -> RequestResult:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="http://localhost:8000",
            transport=transport,
        ) as client:
            return await measure_request(client, "Тестовый вопрос?")

    result = asyncio.run(run())
    assert result.status_code == 200
    assert result.latency_ms >= 0.0


def test_measure_request_returns_zero_status_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async def run() -> RequestResult:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="http://localhost:8000",
            transport=transport,
        ) as client:
            return await measure_request(client, "Тестовый вопрос?")

    result = asyncio.run(run())
    assert result.status_code == 0
    assert result.latency_ms >= 0.0


def test_print_results_outputs_table_when_all_successful(
    capsys: pytest.CaptureFixture[str],
) -> None:
    results = [
        RequestResult(latency_ms=float(i * 10), status_code=200)
        for i in range(1, 21)
    ]
    print_results(results, total_s=1.5)

    captured = capsys.readouterr().out
    assert "Запросы" in captured
    assert "Успешные ответы" in captured
    assert "Latency p50, мс" in captured
    assert "Latency p95, мс" in captured
    assert "Общее время, с" in captured


def test_print_results_raises_when_not_all_200() -> None:
    results = [
        RequestResult(latency_ms=10.0, status_code=200)
        for _ in range(19)
    ] + [RequestResult(latency_ms=10.0, status_code=500)]

    with pytest.raises(SystemExit, match="Не все запросы завершились успешно"):
        print_results(results, total_s=1.0)


def test_main_sends_20_cyclic_questions_concurrently(
    capsys: pytest.CaptureFixture[str],
) -> None:
    received_questions: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(request.content.decode("utf-8"))
        received_questions.append(payload["question"])
        return httpx.Response(200, json={"answer": "ok", "sources": []})

    orig_async_client = httpx.AsyncClient

    def mock_client_factory(**kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig_async_client(**kwargs)

    with patch.object(benchmark_rag.httpx, "AsyncClient", side_effect=mock_client_factory):
        asyncio.run(benchmark_rag.main())

    assert len(received_questions) == 20
    expected = [
        benchmark_rag.QUESTIONS[i % len(benchmark_rag.QUESTIONS)]
        for i in range(20)
    ]
    assert sorted(received_questions) == sorted(expected)
    captured = capsys.readouterr().out
    assert "20" in captured
