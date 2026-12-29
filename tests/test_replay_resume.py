"""Tests for crash recovery, replay and resumed turns."""

from __future__ import annotations

import hashlib
import json
import sys
from typing import ClassVar

import pytest

from quillcoder import checkpoints, cli, session
from quillcoder.agent import UNKNOWN_TOOL_RESULT, Agent
from quillcoder.config import Config
from quillcoder.demo import ScriptedLLM
from quillcoder.dream import collect_pending
from quillcoder.llm import LLMResponse, ToolCall
from quillcoder.memory import MemoryConfig
from quillcoder.permissions import Permission
from quillcoder.replay import inspect_open_turn
from quillcoder.session_log import SessionLog
from quillcoder.tools.base import Tool
from quillcoder.tools.bash import BashTool
from quillcoder.tools.edit import EditFileTool
from quillcoder.tools.read import ReadFileTool
from quillcoder.tools.write import WriteFileTool
from tests.conftest import repl_with

_NO_MEMORY = MemoryConfig(enabled=False)
_TOOLS = [WriteFileTool(), ReadFileTool(), BashTool(), EditFileTool()]


@pytest.fixture(autouse=True)
def isolated_sessions(tmp_path, monkeypatch):
    root = tmp_path / "sessions"
    monkeypatch.setattr(session, "SESSIONS_DIR", root)
    return root


def _write_log(sid: str, records: list[dict], upto: int | None = None) -> SessionLog:
    session.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = session.SESSIONS_DIR / f"{sid}.jsonl"
    chosen = [r for r in records if upto is None or r["seq"] <= upto]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8")
    return SessionLog(sid)


def _agent(sid: str, script=None, tools=None, *, model: str = "m1") -> Agent:
    return Agent(
        llm=ScriptedLLM(list(script or []), model=model),
        tools=list(_TOOLS if tools is None else tools),
        permission=Permission(allow_all=True),
        session_log=SessionLog(sid),
        memory_config=_NO_MEMORY,
    )


def _reference_write(tmp_path, sid: str = "ref", content: str = "new content\n", prior: str = "old content\n"):
    target = tmp_path / "note.txt"
    target.write_text(prior, encoding="utf-8")
    agent = _agent(sid, [
        LLMResponse(content="", tool_calls=[ToolCall(
            id="w1", name="write_file", arguments={"file_path": str(target), "content": content},
        )], finish_reason="tool_calls"),
        LLMResponse(content="all done", finish_reason="stop"),
    ])
    assert agent.chat("write it") == "all done"
    return target, SessionLog(sid).records()


def _find(records: list[dict], predicate) -> int:
    return next(r["seq"] for r in records if predicate(r))


def test_resume_model_pending_after_step_start(tmp_path):
    target, records = _reference_write(tmp_path, "case")
    cut = _find(records, lambda r: r.get("event") == "step_start")
    _write_log("case", records, cut)
    target.write_text("old content\n", encoding="utf-8")

    agent = _agent("case", [LLMResponse(content="resumed final", finish_reason="stop")])
    assert len(SessionLog("case").records()) == cut  # inspection does not mutate the log
    info = inspect_open_turn(SessionLog("case"))
    assert info["phase"] == "model_pending" and info["step_started"] is True and info["step"] == 1

    assert agent.resume_turn() == "resumed final"
    log = SessionLog("case")
    assert log.turns()[-1]["status"] == "completed"
    assert target.read_text(encoding="utf-8") == "old content\n"
    assert len([r for r in log.records() if r.get("role") == "user"]) == 1


def test_resume_missing_tool_start_is_unknown_for_write(tmp_path):
    target, records = _reference_write(tmp_path, "case")
    cut = _find(records, lambda r: r.get("role") == "assistant" and r.get("tool_calls"))
    _write_log("case", records, cut)
    target.write_text("old content\n", encoding="utf-8")

    agent = _agent("case", [LLMResponse(content="after", finish_reason="stop")])
    assert inspect_open_turn(SessionLog("case"))["phase"] == "tools_pending"
    assert agent.resume_turn() == "after"

    results = [r for r in SessionLog("case").records() if r.get("role") == "tool"]
    assert [r["content"] for r in results] == [UNKNOWN_TOOL_RESULT]
    assert target.read_text(encoding="utf-8") == "old content\n"


def test_resume_missing_tool_start_reruns_readonly_tool(tmp_path):
    target = tmp_path / "readme.txt"
    target.write_text("read me\n", encoding="utf-8")
    agent = _agent("case", [
        LLMResponse(content="", tool_calls=[ToolCall(
            id="r1", name="read_file", arguments={"file_path": str(target)},
        )], finish_reason="tool_calls"),
        LLMResponse(content="final", finish_reason="stop"),
    ])
    assert agent.chat("read") == "final"
    records = SessionLog("case").records()
    cut = _find(records, lambda r: r.get("role") == "assistant" and r.get("tool_calls"))
    _write_log("case", records, cut)

    resumed = _agent("case", [LLMResponse(content="resumed", finish_reason="stop")])
    assert resumed.resume_turn() == "resumed"
    results = [r for r in SessionLog("case").records() if r.get("role") == "tool"]
    assert len(results) == 1 and "read me" in results[0]["content"]


@pytest.mark.parametrize(
    ("disk", "fragment", "final_file", "pending_after"),
    [
        ("new content\n", "already taken effect", "new content\n", 0),
        ("old content\n", "Wrote", "new content\n", 1),
        ("something else\n", "changed since the interrupted write_file", "something else\n", 0),
    ],
)
def test_resume_write_effect_outcomes(tmp_path, disk, fragment, final_file, pending_after):
    target, records = _reference_write(tmp_path, "case")
    cut = _find(records, lambda r: r.get("event") == "tool_start")
    _write_log("case", records, cut)
    target.write_text(disk, encoding="utf-8")
    checkpoints.clear()

    agent = _agent("case", [LLMResponse(content="done", finish_reason="stop")])
    assert agent.resume_turn() == "done"

    log = SessionLog("case")
    results = [r for r in log.records() if r.get("role") == "tool"]
    assert len(results) == 1 and fragment in results[0]["content"]
    assert target.read_text(encoding="utf-8") == final_file
    assert checkpoints.pending() == pending_after
    if pending_after:
        entry = checkpoints.pending_entries()[0]
        assert entry["session_id"] == "case"
        assert entry["call_id"] == "w1"
        assert entry["seq"] == cut


def test_edit_effect_hashes_match_crlf_output_and_resume(tmp_path):
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    prior = target.read_bytes()
    expected = b"ONE\r\nTWO\r\nthree\r\n"
    agent = _agent("case", [
        LLMResponse(content="", tool_calls=[ToolCall(
            id="e1", name="edit_file",
            arguments={"file_path": str(target), "old_string": "one\ntwo", "new_string": "ONE\nTWO"},
        )], finish_reason="tool_calls"),
        LLMResponse(content="done", finish_reason="stop"),
    ])
    assert agent.chat("edit") == "done"
    records = SessionLog("case").records()
    start = next(r for r in records if r.get("event") == "tool_start")
    assert target.read_bytes() == expected
    assert start["effect"]["target_hash"] == hashlib.sha256(expected).hexdigest()
    assert start["effect"]["prior_hash"] == hashlib.sha256(prior).hexdigest()

    cut = start["seq"]
    # applied: target already on disk
    _write_log("case", records, cut)
    target.write_bytes(expected)
    resumed = _agent("case", [LLMResponse(content="a", finish_reason="stop")])
    assert resumed.resume_turn() == "a"
    applied = next(r for r in SessionLog("case").records() if r.get("role") == "tool")
    assert applied["content"].count("already taken effect") == 1

    # retry: old bytes on disk
    _write_log("case", records, cut)
    target.write_bytes(prior)
    checkpoints.clear()
    resumed = _agent("case", [LLMResponse(content="b", finish_reason="stop")])
    assert resumed.resume_turn() == "b"
    result = next(r for r in SessionLog("case").records() if r.get("role") == "tool")
    assert result["content"].startswith("Edited") and target.read_bytes() == expected


def test_resume_started_bash_returns_unknown_without_executing(tmp_path):
    marker = tmp_path / "marker.txt"
    records = [
        {"seq": 1, "kind": "meta", "schema_version": 2, "ts": 1.0},
        {"seq": 2, "kind": "mark", "name": "turn-1", "note": "", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 3, "kind": "chat", "role": "user", "content": "run", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 4, "kind": "event", "event": "step_start", "turn": 1, "step": 1,
         "model": "m1", "fold_seq": 0, "context_hash": "x", "ts": 1.0},
        {"seq": 5, "kind": "chat", "role": "assistant", "content": None, "turn": 1, "step": 1,
         "tool_calls": [{"id": "b1", "type": "function", "function": {
             "name": "bash", "arguments": json.dumps({"command": f"touch {marker}"}),
         }}], "ts": 1.0},
        {"seq": 6, "kind": "event", "event": "tool_start", "turn": 1, "step": 1,
         "tool_call_id": "b1", "tool": "bash", "args_digest": "x", "mutating": True,
         "retry_safe": False, "reversible": False, "ts": 1.0},
    ]
    _write_log("case", records, 6)
    agent = _agent("case", [LLMResponse(content="done", finish_reason="stop")])
    assert agent.resume_turn() == "done"
    results = [r for r in SessionLog("case").records() if r.get("role") == "tool"]
    assert [r["content"] for r in results] == [UNKNOWN_TOOL_RESULT]
    assert not marker.exists()


@pytest.mark.parametrize("cut_after", ["tool_result", "step_end"])
def test_resume_results_complete_closes_step_and_continues(tmp_path, cut_after):
    target, records = _reference_write(tmp_path, "case")
    if cut_after == "tool_result":
        cut = _find(records, lambda r: r.get("role") == "tool")
    else:
        cut = _find(records, lambda r: r.get("event") == "step_end")
    _write_log("case", records, cut)
    target.write_text("new content\n", encoding="utf-8")

    agent = _agent("case", [LLMResponse(content="continued", finish_reason="stop")])
    assert inspect_open_turn(SessionLog("case"))["phase"] == "results_complete"
    assert agent.resume_turn() == "continued"
    log = SessionLog("case")
    assert any(r.get("event") == "step_end" and r.get("step") == 1 for r in log.records())
    assert log.turns()[-1]["status"] == "completed"
    assert log.turns()[-1]["steps"] == 2


def test_resume_final_assistant_closes_turn_without_model_call(tmp_path):
    target, records = _reference_write(tmp_path, "case")
    cut = _find(records, lambda r: r.get("role") == "assistant" and not r.get("tool_calls"))
    _write_log("case", records, cut)
    target.write_text("new content\n", encoding="utf-8")

    agent = _agent("case", [])  # any model call would raise
    assert inspect_open_turn(SessionLog("case"))["phase"] == "final_pending_close"
    assert agent.resume_turn() == "all done"
    log = SessionLog("case")
    assert log.turns()[-1]["status"] == "completed"
    assert any(r.get("event") == "step_end" and r.get("step") == 2 for r in log.records())


def test_closed_interrupted_turn_is_not_auto_resumed(tmp_path):
    records = [
        {"seq": 1, "kind": "meta", "schema_version": 2, "ts": 1.0},
        {"seq": 2, "kind": "mark", "name": "turn-1", "note": "", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 3, "kind": "chat", "role": "user", "content": "go", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 4, "kind": "event", "event": "step_start", "turn": 1, "step": 1,
         "model": "m1", "fold_seq": 0, "context_hash": "x", "ts": 1.0},
        {"seq": 5, "kind": "event", "event": "step_end", "turn": 1, "step": 1,
         "status": "interrupted", "ts": 1.0},
        {"seq": 6, "kind": "event", "event": "turn_end", "turn": 1, "step": 1,
         "status": "interrupted", "ts": 1.0},
    ]
    _write_log("case", records, 6)
    agent = _agent("case", [])
    message = agent.resume_turn()
    assert "interrupted" in message and "new message" in message
    assert len(SessionLog("case").records()) == 6


def test_chat_abandons_open_turn_as_interrupted(tmp_path):
    target, records = _reference_write(tmp_path, "case")
    cut = _find(records, lambda r: r.get("event") == "tool_start")
    _write_log("case", records, cut)
    target.write_text("old content\n", encoding="utf-8")

    agent = _agent("case", [LLMResponse(content="fresh reply", finish_reason="stop")])
    assert agent.chat("new question") == "fresh reply"
    log = SessionLog("case")
    assert [t["status"] for t in log.turns()] == ["interrupted", "completed"]
    interrupted = next(r for r in log.records() if r.get("role") == "tool")
    assert interrupted["content"] == "[interrupted]"
    assert target.read_text(encoding="utf-8") == "old content\n"


class _BoomTool(Tool):
    name = "boom"
    description = "raises KeyboardInterrupt"
    parameters: ClassVar[dict] = {"type": "object", "properties": {}, "required": []}

    def execute(self):
        raise KeyboardInterrupt


def test_chat_writes_turn_end_on_interrupt_and_failure():
    agent = Agent(
        llm=ScriptedLLM([LLMResponse(content="", tool_calls=[ToolCall(
            id="c1", name="boom", arguments={},
        )], finish_reason="tool_calls")], model="m1"),
        tools=[_BoomTool()],
        session_log=SessionLog("interrupt"),
        memory_config=_NO_MEMORY,
    )
    with pytest.raises(KeyboardInterrupt):
        agent.chat("go")
    log = SessionLog("interrupt")
    assert log.turns()[-1]["status"] == "interrupted"
    assert any(r.get("event") == "step_end" and r.get("status") == "interrupted" for r in log.records())

    class _FailingLLM:
        model = "m1"

        def chat(self, **kwargs):
            raise RuntimeError("boom")

    failing = Agent(llm=_FailingLLM(), tools=[], session_log=SessionLog("failed"), memory_config=_NO_MEMORY)
    with pytest.raises(RuntimeError):
        failing.chat("go")
    failed_log = SessionLog("failed")
    assert failed_log.turns()[-1]["status"] == "failed"
    assert any(r.get("event") == "turn_end" and r.get("status") == "failed" for r in failed_log.records())


def test_dream_only_consumes_completed_turns():
    records = [
        {"seq": 1, "kind": "meta", "schema_version": 2, "ts": 1.0},
        {"seq": 2, "kind": "mark", "name": "turn-1", "note": "", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 3, "kind": "chat", "role": "user", "content": "done prompt", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 4, "kind": "event", "event": "step_start", "turn": 1, "step": 1,
         "model": "m", "fold_seq": 0, "context_hash": "x", "ts": 1.0},
        {"seq": 5, "kind": "chat", "role": "assistant", "content": "done answer", "turn": 1, "step": 1, "ts": 1.0},
        {"seq": 6, "kind": "event", "event": "step_end", "turn": 1, "step": 1,
         "status": "completed", "ts": 1.0},
        {"seq": 7, "kind": "event", "event": "turn_end", "turn": 1, "step": 1,
         "status": "completed", "ts": 1.0},
        {"seq": 8, "kind": "mark", "name": "turn-2", "note": "", "turn": 2, "step": 0, "ts": 1.0},
        {"seq": 9, "kind": "chat", "role": "user", "content": "half prompt", "turn": 2, "step": 0, "ts": 1.0},
        {"seq": 10, "kind": "event", "event": "step_start", "turn": 2, "step": 1,
         "model": "m", "fold_seq": 0, "context_hash": "x", "ts": 1.0},
        {"seq": 11, "kind": "chat", "role": "assistant", "content": "half answer", "turn": 2, "step": 1, "ts": 1.0},
        {"seq": 12, "kind": "event", "event": "step_end", "turn": 2, "step": 1,
         "status": "interrupted", "ts": 1.0},
        {"seq": 13, "kind": "event", "event": "turn_end", "turn": 2, "step": 1,
         "status": "interrupted", "ts": 1.0},
        {"seq": 14, "kind": "mark", "name": "turn-3", "note": "", "turn": 3, "step": 0, "ts": 1.0},
        {"seq": 15, "kind": "chat", "role": "user", "content": "open prompt", "turn": 3, "step": 0, "ts": 1.0},
        {"seq": 16, "kind": "event", "event": "step_start", "turn": 3, "step": 1,
         "model": "m", "fold_seq": 0, "context_hash": "x", "ts": 1.0},
        {"seq": 17, "kind": "chat", "role": "assistant", "content": "open answer", "turn": 3, "step": 1, "ts": 1.0},
    ]
    _write_log("dream", records)
    deltas = collect_pending(SessionLog("dream"))
    assert len(deltas) == 1
    delta = deltas[0]
    assert [r["seq"] for r in delta["records"]] == [3, 5]
    assert delta["cutoff"] == 7


def _write_open_log(sid: str = "hint"):
    records = [
        {"seq": 1, "kind": "meta", "schema_version": 2, "ts": 1.0},
        {"seq": 2, "kind": "mark", "name": "turn-1", "note": "", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 3, "kind": "chat", "role": "user", "content": "finish this", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 4, "kind": "event", "event": "step_start", "turn": 1, "step": 1,
         "model": "m1", "fold_seq": 0, "context_hash": "x", "ts": 1.0},
    ]
    _write_log(sid, records, 4)
    session.save_session([], "m1", sid)


def test_cli_resume_only_hints_and_continue_turn_resumes(monkeypatch, capsys):
    _write_open_log("hint")
    monkeypatch.setenv("CORECODER_MODEL", "m1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CORECODER_MEMORY_ENABLED", "0")
    script: list[LLMResponse] = []
    monkeypatch.setattr(cli, "LLM", lambda **kwargs: ScriptedLLM(script, model="m1"))
    monkeypatch.setattr(cli, "LiteLLM", cli.LLM)
    monkeypatch.setattr(cli, "load_mcp_tools", list)
    monkeypatch.setattr(cli, "load_hooks", lambda: None)
    monkeypatch.setattr(cli, "load_project_instructions", lambda: "")
    monkeypatch.setattr(cli, "_repl", lambda agent, config: None)

    monkeypatch.setattr(sys, "argv", ["quillcoder", "-r", "hint"])
    cli.main()
    out = capsys.readouterr().out
    assert "Unfinished turn 1" in out
    assert "pending tool call" in out
    assert SessionLog("hint").turns()[-1]["status"] == "open"

    script.append(LLMResponse(content="resumed by flag", finish_reason="stop"))
    monkeypatch.setattr(sys, "argv", ["quillcoder", "-r", "hint", "--continue-turn"])
    cli.main()
    out = capsys.readouterr().out
    assert "resumed by flag" in out
    assert SessionLog("hint").turns()[-1]["status"] == "completed"


def test_cli_continue_turn_requires_resume(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["quillcoder", "--continue-turn"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "--continue-turn requires --resume or --continue" in capsys.readouterr().err


def test_repl_continue_resumes_open_turn_and_reports_empty(tmp_path, monkeypatch, capsys):
    _write_open_log("replresume")
    agent = Agent(
        llm=ScriptedLLM([LLMResponse(content="continued ok", finish_reason="stop")], model="m1"),
        tools=[],
        session_log=SessionLog("replresume"),
        memory_config=_NO_MEMORY,
    )
    config = Config(model="m1", api_key="x", memory=_NO_MEMORY)
    repl_with(monkeypatch, agent, ["/continue", "quit"], config=config)
    out = capsys.readouterr().out
    assert "continued ok" in out
    assert SessionLog("replresume").turns()[-1]["status"] == "completed"

    repl_with(monkeypatch, agent, ["/continue", "quit"], config=config)
    out = capsys.readouterr().out
    assert "No unfinished turn to resume" in out
