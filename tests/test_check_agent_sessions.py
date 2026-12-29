import asyncio
import re
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from scripts import check_agent_sessions
from scripts.check_agent_sessions import (
    DIALOGUES,
    DialogueResult,
    check_invalid_session_id,
    print_results,
    run_dialogue,
)
from src.agents import AgentResult
from src.app import AgentChatService, app, get_agent_chat_service


class _FakeStatefulAgent:
    """Имитирует агента, который читает маркер только из переданной history."""

    async def run(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        await asyncio.sleep(0.005)
        messages = list(history or [])
        messages.append({"role": "user", "content": message})

        full_user_text = " ".join(
            item["content"]
            for item in messages
            if item.get("role") == "user"
        )
        found_markers = re.findall(r"(ALPHA-314|BETA-271)", full_user_text)
        marker_part = ", ".join(sorted(set(found_markers))) or "NO_MARKER"
        answer = f"OK ({marker_part})"

        messages.append({"role": "assistant", "content": answer})
        return AgentResult(answer=answer, messages=messages, trace=[])


def test_run_dialogue_and_invalid_session_against_asgi_app() -> None:
    service = AgentChatService(_FakeStatefulAgent())  # type: ignore[arg-type]
    app.dependency_overrides[get_agent_chat_service] = lambda: service

    async def _run() -> tuple[DialogueResult, DialogueResult, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            alpha, beta = await asyncio.gather(
                run_dialogue(client, "dialog-alpha", DIALOGUES["dialog-alpha"]),
                run_dialogue(client, "dialog-beta", DIALOGUES["dialog-beta"]),
            )
            invalid_status = await check_invalid_session_id(client)
            return alpha, beta, invalid_status

    try:
        alpha, beta, invalid_status = asyncio.run(_run())
    finally:
        app.dependency_overrides.clear()

    assert len(alpha.answers) == 5
    assert len(beta.answers) == 5
    assert "ALPHA-314" in alpha.answers[-1]
    assert "BETA-271" not in " ".join(alpha.answers)
    assert "BETA-271" in beta.answers[-1]
    assert "ALPHA-314" not in " ".join(beta.answers)
    assert invalid_status == 422


def test_print_results_passes_and_fails(
    capsys: pytest.CaptureFixture[str],
) -> None:
    alpha_ok = DialogueResult(
        "dialog-alpha",
        ["ok", "28", "ALPHA-314", "23", "ALPHA-314"],
    )
    beta_ok = DialogueResult(
        "dialog-beta",
        ["ok", "30", "BETA-271", "37", "BETA-271"],
    )
    print_results(alpha_ok, beta_ok, 422)
    output = capsys.readouterr().out
    assert "OK" in output
    assert "FAIL" not in output

    alpha_leaked = DialogueResult(
        "dialog-alpha",
        ["ok", "28", "BETA-271", "23", "ALPHA-314"],
    )
    with pytest.raises(SystemExit, match="Изоляция сессий нарушена"):
        print_results(alpha_leaked, beta_ok, 422)


def test_main_executes_both_dialogues_and_validation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    service = AgentChatService(_FakeStatefulAgent())  # type: ignore[arg-type]
    app.dependency_overrides[get_agent_chat_service] = lambda: service
    real_async_client = httpx.AsyncClient

    def _patched_client(**kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.ASGITransport(app=app)
        return real_async_client(**kwargs)

    try:
        with patch.object(
            check_agent_sessions.httpx,
            "AsyncClient",
            side_effect=_patched_client,
        ):
            asyncio.run(check_agent_sessions.main())
    finally:
        app.dependency_overrides.clear()

    output = capsys.readouterr().out
    assert "Неверный session_id возвращает 422" in output
    assert "FAIL" not in output
