import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from freefall.brain import BrainConfig, RunResult
from freefall.config import Config
from freefall.server.session import Session


async def plan(outcome):
    session = Session(Config())
    session.emit = AsyncMock()
    task = session.tasks.add("offline test", activate=True)
    run = AsyncMock(side_effect=outcome) if isinstance(outcome, Exception) else AsyncMock(return_value=outcome)
    try:
        await session.plan(SimpleNamespace(cfg=BrainConfig(), run=run), task)
        errors = [call.kwargs for call in session.emit.await_args_list if call.args == ("error",)]
        return errors, session.tasks.notes(task.id)
    finally:
        await session.close()


@pytest.mark.parametrize("result, reason", [
    (RunResult("max_turns", turns=1), "Stopped after 1 turn without finishing"),
    (RunResult("max_turns", turns=6), "Stopped after 6 turns"),
    (RunResult("timeout"), "Task exceeded its time limit"),
    (RunResult("unverified", summary="done", error="no verdict"), "without verification: no verdict"),
    (RunResult("stopped", summary="user interrupted"), "user interrupted"),
    (RunResult("error", error="HTTP 401 Unauthorized"), "HTTP 401 Unauthorized"),
])
def test_failure_reason_reaches_client_history_and_log(result, reason, capsys):
    errors, notes = asyncio.run(plan(result))
    assert len(notes) == 1 and reason in notes[0]
    assert errors == [{"code": result.status, "message": notes[0]}]
    assert capsys.readouterr().err.splitlines() == [notes[0]]


@pytest.mark.parametrize("raised", [False, True])
def test_failure_scrubs_credentials_before_logging(raised, monkeypatch, capsys):
    secret = "synthetic-test-value"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    detail = f"HTTP 429\n{secret} Bearer abcdef123456"
    outcome = RuntimeError(detail) if raised else RunResult("error", error=detail)
    errors, notes = asyncio.run(plan(outcome))
    message, = notes
    assert "HTTP 429" in message and secret not in message and "abcdef123456" not in message
    assert errors == [{"code": "task" if raised else "error", "message": message}]
    assert capsys.readouterr().err.splitlines() == [message]


@pytest.mark.parametrize("status", ["done", "asked"])
def test_normal_outcome_keeps_summary_without_error(status, capsys):
    assert asyncio.run(plan(RunResult(status, summary="hello"))) == ([], ["hello"])
    assert not capsys.readouterr().err


@pytest.mark.parametrize("line", [
    'type "private note"', 'type #3 "private note"', 'write "private note"', 'type "truncated',
])
def test_stuck_never_repeats_command_text_to_client_history_or_log(line, capsys):
    # The repeat guard may include raw commands, even cut off mid-argument.
    detail = f"the same actions ran twice without finishing: click 10 10; {line}"
    result = RunResult("stuck", summary=line, error=detail)
    errors, notes = asyncio.run(plan(result))
    message = "Task stuck: repeated actions made no progress"
    assert errors == [{"code": "stuck", "message": message}]
    assert notes == [message]
    assert capsys.readouterr().err.splitlines() == [message]


def test_unverified_history_explains_failure_instead_of_claiming_success():
    result = RunResult("unverified", summary="Message sent", error="no verification verdict")
    _, notes = asyncio.run(plan(result))
    assert notes == ["Task ended without verification: no verification verdict"]
