import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from src import agents
from src.agents import AgentResult, SimpleReActAgent, calculate, search_faq
from src.app import AgentChatService, app, get_agent_chat_service
from src.settings import Settings


def _make_settings() -> Settings:
    return Settings(
        openai_api_key="sk-test-key",
        base_url="http://localhost:11434/v1",
    )


def _tool_call_response(call_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id=call_id,
                            function=SimpleNamespace(
                                name=name,
                                arguments=json.dumps(arguments, ensure_ascii=False),
                            ),
                        )
                    ],
                )
            )
        ]
    )


def test_tools_search_faq_and_calculate() -> None:
    assert "14 дней" in search_faq("Какой срок на возврат?")
    assert search_faq("неизвестный вопрос") == "В базе FAQ подходящего ответа нет."
    assert calculate(14, 2, "multiply") == "Результат: 28."
    assert calculate(28, 5, "subtract") == "Результат: 23."
    assert calculate(10, 0, "divide") == "На ноль делить нельзя."


def test_agent_main_runs_two_turns_and_closes_client(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_settings = _make_settings()
    fake_client = AsyncMock()
    fake_client.create_chat_completion.side_effect = [
        _tool_call_response(
            "call_1",
            "search_faq",
            {"thought": "Ищу срок возврата", "query": "возврат"},
        ),
        _tool_call_response(
            "call_2",
            "calculate",
            {
                "thought": "Умножаю 14 на 2",
                "left": 14,
                "right": 2,
                "operation": "multiply",
            },
        ),
        _tool_call_response(
            "call_3",
            "finish",
            {"thought": "Ответ готов", "answer": "28 дней"},
        ),
        _tool_call_response(
            "call_4",
            "calculate",
            {
                "thought": "Вычитаю 5 из 28",
                "left": 28,
                "right": 5,
                "operation": "subtract",
            },
        ),
        _tool_call_response(
            "call_5",
            "finish",
            {"thought": "Второй ответ готов", "answer": "23"},
        ),
    ]

    with (
        patch("src.settings.get_settings", return_value=fake_settings),
        patch.object(agents, "LLMClient", return_value=fake_client),
    ):
        asyncio.run(agents.main())

    fake_client.close.assert_awaited_once()
    output = capsys.readouterr().out
    assert "Ответ: 28 дней" in output
    assert "Ответ: 23" in output


def test_agent_chat_service_preserves_history_per_session_and_locks() -> None:
    async def _run() -> None:
        fake_agent = AsyncMock(spec=SimpleReActAgent)

        async def _fake_run(message: str, history: list | None = None) -> AgentResult:
            await asyncio.sleep(0.01)
            new_messages = list(history or []) + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": f"echo:{message}"},
            ]
            return AgentResult(
                answer=f"echo:{message}",
                messages=new_messages,
                trace=[],
            )

        fake_agent.run.side_effect = _fake_run
        service = AgentChatService(fake_agent)

        r1, r2 = await asyncio.gather(
            service.chat("session-1", "msg-1"),
            service.chat("session-1", "msg-2"),
        )
        assert r1.answer == "echo:msg-1"
        assert r2.answer == "echo:msg-2"
        assert len(service._histories["session-1"]) == 4

        r_other = await service.chat("session-2", "other")
        assert r_other.answer == "echo:other"
        assert len(service._histories["session-2"]) == 2

    asyncio.run(_run())


def test_agent_chat_endpoint_returns_answer_and_validates_session_id() -> None:
    fake_service = AsyncMock(spec=AgentChatService)
    fake_service.chat.return_value = AgentResult(
        answer="Возврат возможен в течение 14 дней.",
        messages=[],
        trace=[],
    )

    app.dependency_overrides[get_agent_chat_service] = lambda: fake_service
    try:
        client = TestClient(app)
        response = client.post(
            "/agent/chat",
            json={
                "session_id": "session-42",
                "message": "Узнай срок возврата товара.",
            },
        )
        assert response.status_code == 200
        assert response.json() == {
            "answer": "Возврат возможен в течение 14 дней."
        }
        fake_service.chat.assert_awaited_once_with(
            "session-42",
            "Узнай срок возврата товара.",
        )

        invalid_response = client.post(
            "/agent/chat",
            json={
                "session_id": "invalid session id!",
                "message": "Привет",
            },
        )
        assert invalid_response.status_code == 422
    finally:
        app.dependency_overrides.clear()

