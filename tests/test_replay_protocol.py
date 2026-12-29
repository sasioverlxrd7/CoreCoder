"""Tests for the turn/step/record log protocol and its projections."""

from __future__ import annotations

import threading
import time
from typing import ClassVar

import pytest

from quillcoder import session
from quillcoder.agent import Agent
from quillcoder.context import ContextManager
from quillcoder.demo import ScriptedLLM
from quillcoder.llm import LLMResponse, ToolCall
from quillcoder.memory import MemoryConfig
from quillcoder.permissions import Permission
from quillcoder.session_log import SessionLog
from quillcoder.tools.base import Tool
from quillcoder.tools.todo import TodoWriteTool
from quillcoder.tools.write import WriteFileTool


@pytest.fixture(autouse=True)
def isolated_sessions(tmp_path, monkeypatch):
    root = tmp_path / "sessions"
    monkeypatch.setattr(session, "SESSIONS_DIR", root)
    return root


def _agent(sid: str, script: list[LLMResponse], tools=None, model: str = "test-model") -> Agent:
    return Agent(
        llm=ScriptedLLM(script, model=model),
        tools=tools or [],
        permission=Permission(allow_all=True),
        session_log=SessionLog(sid),
        memory_config=MemoryConfig(enabled=False),
    )


def test_fresh_log_records_protocol_and_projection(tmp_path):
    target = tmp_path / "note.txt"
    target.write_text("v1\n", encoding="utf-8")
    agent = _agent("proto", [
        LLMResponse(
            content="",
            tool_calls=[ToolCall(id="w1", name="write_file", arguments={
                "file_path": str(target), "content": "v2\n",
            })],
            prompt_tokens=10,
            completion_tokens=5,
            finish_reason="tool_calls",
        ),
        LLMResponse(content="done", prompt_tokens=12, completion_tokens=3, finish_reason="stop"),
    ], tools=[WriteFileTool(), TodoWriteTool()])

    assert agent.chat("do it") == "done"

    log = SessionLog("proto")
    records = log.records()
    assert records[0]["kind"] == "meta"
    assert records[0]["schema_version"] == 2
    assert records[0]["seq"] == 1

    mark = next(r for r in records if r.get("kind") == "mark")
    user = next(r for r in records if r.get("role") == "user")
    assert mark["name"] == "turn-1" and mark["seq"] < user["seq"]
    assert user["turn"] == 1 and user["step"] == 0

    step_starts = [r for r in records if r.get("event") == "step_start"]
    assert [r["step"] for r in step_starts] == [1, 2]
    assert step_starts[0]["model"] == "test-model"
    assert step_starts[0]["fold_seq"] == 0
    assert len(step_starts[0]["context_hash"]) == 64

    assistant = next(r for r in records if r.get("role") == "assistant" and r.get("tool_calls"))
    assert assistant["model"] == "test-model"
    assert assistant["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}
    assert assistant["finish_reason"] == "tool_calls"
    assert assistant["duration_ms"] >= 0

    tool_start = next(r for r in records if r.get("event") == "tool_start")
    assert tool_start["tool_call_id"] == "w1"
    assert tool_start["tool"] == "write_file"
    assert len(tool_start["args_digest"]) == 64
    effect = tool_start["effect"]
    assert effect["call_id"] == "w1"
    assert effect["path"] == str(target.resolve())
    assert len(effect["prior_hash"]) == 64 and len(effect["target_hash"]) == 64

    tool_result = next(r for r in records if r.get("role") == "tool")
    assert tool_result["tool_call_id"] == "w1"
    assert tool_result["status"] == "ok"
    assert tool_result["duration_ms"] >= 0

    turn_end = next(r for r in records if r.get("event") == "turn_end")
    assert turn_end["status"] == "completed"
    assert log.turns() == [{
        "turn": 1, "start_seq": user["seq"], "end_seq": turn_end["seq"],
        "status": "completed", "steps": 2,
    }]
    assert [(s["step"], s["status"]) for s in log.steps(1)] == [(1, "completed"), (2, "completed")]
    assert all(r.get("turn") == 1 and r.get("step") == 1 for r in log.records_in(1, 1))
    assert log.records(kind="event") == [r for r in records if r.get("kind") == "event"]

    runtime = log.state()["runtime"]
    assert runtime["plan_mode"] is False
    assert runtime["todo"] == []
    assert set(runtime) == {"todo", "cwd", "plan_mode", "plan"}
    assert log.state_at(records[0]["seq"]) == {"context": {}, "memory": {}, "runtime": {}}


def test_marks_and_state_at_merge_snapshots():
    log = SessionLog("merge")
    log.append_state(context={"fold_seq": 5, "summary": "s1"})
    log.append_state(memory={"dream_seq": 3})
    log.append_state(context={"fold_seq": 9}, runtime={"plan_mode": True})
    mark_seq = log.append({"kind": "mark", "name": "cp", "note": "n", "turn": 1, "step": 0})

    assert log.state_at(2)["context"]["fold_seq"] == 5
    merged = log.state_at(mark_seq)
    assert merged["context"] == {"fold_seq": 9, "summary": "s1"}
    assert merged["memory"] == {"dream_seq": 3}
    assert merged["runtime"] == {"plan_mode": True}
    assert [m["name"] for m in log.marks()] == ["cp"]


class _GateTool(Tool):
    name = "gate"
    description = "waits for the sibling to be recorded"
    parameters: ClassVar[dict] = {"type": "object", "properties": {}, "required": []}

    def __init__(self, release: threading.Event):
        self.release = release

    def execute(self) -> str:
        assert self.release.wait(2)
        return "slow result"


class _ReleaseTool(Tool):
    name = "release"
    description = "finishes immediately"
    parameters: ClassVar[dict] = {"type": "object", "properties": {}, "required": []}

    def execute(self) -> str:
        return "fast result"


def test_parallel_batch_writes_all_starts_then_results_by_completion_and_view_by_call_order():
    release = threading.Event()
    log = SessionLog("parallel")
    agent = Agent(
        llm=ScriptedLLM([
            LLMResponse(content="", tool_calls=[
                ToolCall(id="slow", name="gate", arguments={}),
                ToolCall(id="fast", name="release", arguments={}),
            ], finish_reason="tool_calls"),
            LLMResponse(content="done", finish_reason="stop"),
        ], model="test-model"),
        tools=[_GateTool(release), _ReleaseTool()],
        permission=Permission(allow_all=True),
        session_log=log,
        memory_config=MemoryConfig(enabled=False),
    )
    result: list[str] = []
    worker = threading.Thread(target=lambda: result.append(agent.chat("go")))
    worker.start()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if any(r.get("role") == "tool" for r in log.records()):
            break
        time.sleep(0.005)
    assert any(r.get("role") == "tool" for r in log.records())
    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert result == ["done"]

    records = log.records()
    starts = [r for r in records if r.get("event") == "tool_start"]
    assert [r["tool_call_id"] for r in starts] == ["slow", "fast"]
    results = [r for r in records if r.get("role") == "tool"]
    assert [r["tool_call_id"] for r in results] == ["fast", "slow"]

    view = ContextManager(log=log).rebuild_view()
    assert [m["tool_call_id"] for m in view if m.get("role") == "tool"] == ["slow", "fast"]
    assert [m["tool_call_id"] for m in agent.messages if m.get("role") == "tool"] == ["slow", "fast"]
