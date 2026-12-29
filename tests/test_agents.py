import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from src import agents
from src.agents import SimpleReActAgent, calculate, search_faq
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
        patch.object(agents, "get_settings", return_value=fake_settings),
        patch.object(agents, "LLMClient", return_value=fake_client),
    ):
        asyncio.run(agents.main())

    fake_client.close.assert_awaited_once()
    output = capsys.readouterr().out
    assert "Ответ: 28 дней" in output
    assert "Ответ: 23" in output
