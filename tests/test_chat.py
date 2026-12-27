import asyncio
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException


@pytest.fixture
def chat(tmp_path, monkeypatch):
    path = shutil.copy(
        Path(__file__).resolve().parents[1] / "task_06/main.py", tmp_path
    )
    monkeypatch.setenv("GEMINI_API_KEY", " test-only ")
    sdk = Mock()
    sdk.function_tool = lambda f: f
    sdk.Runner.run = AsyncMock(return_value=SimpleNamespace(final_output="answer"))
    monkeypatch.setitem(sys.modules, "agents", sdk)
    return SimpleNamespace(load=lambda: runpy.run_path(path), sdk=sdk)


def test_missing_key_rejected_before_client_init(chat, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        chat.load()
    chat.sdk.AsyncOpenAI.assert_not_called()


def test_reads_task_local_env(chat, monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=local", encoding="utf-8")
    chat.load()
    assert chat.sdk.AsyncOpenAI.call_args.kwargs["api_key"] == "local"


def test_rejects_empty_input_and_serves_valid_message(chat):
    api = chat.load()
    assert chat.sdk.AsyncOpenAI.call_args.kwargs["api_key"] == "test-only"
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api["chat"](api["Message"](user_id="1", text=" ")))
    assert exc.value.status_code == 400
    chat.sdk.Runner.run.assert_not_called()
    response = asyncio.run(api["chat"](api["Message"](user_id="1", text="hello")))
    assert response.reply == "answer"
    assert response.user_id == "1"


def test_sanitizes_upstream_failures(chat, capsys):
    api = chat.load()
    chat.sdk.Runner.run.side_effect = RuntimeError("sensitive provider detail")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api["chat"](api["Message"](user_id="1", text="test")))
    assert exc.value.status_code == 502
    assert "sensitive" not in exc.value.detail
    assert capsys.readouterr() == ("", "")
