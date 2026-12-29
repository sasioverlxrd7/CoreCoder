"""Tests for marks, branching, rewind and runtime-state restore."""

from __future__ import annotations

import pytest

from quillcoder import checkpoints, session
from quillcoder.agent import Agent
from quillcoder.config import Config
from quillcoder.demo import ScriptedLLM
from quillcoder.llm import LLMResponse, ToolCall
from quillcoder.memory import MemoryConfig
from quillcoder.permissions import Permission
from quillcoder.session_log import SessionLog
from quillcoder.session_memory import SessionMemoryStore
from quillcoder.tools.bash import get_tracked_cwd, set_tracked_cwd
from quillcoder.tools.todo import TodoWriteTool
from quillcoder.tools.write import WriteFileTool
from tests.conftest import repl_with

_NO_MEMORY = MemoryConfig(enabled=False)


@pytest.fixture(autouse=True)
def isolated_sessions(tmp_path, monkeypatch):
    root = tmp_path / "sessions"
    monkeypatch.setattr(session, "SESSIONS_DIR", root)
    return root


def _agent(sid: str, script=None, tools=None) -> Agent:
    return Agent(
        llm=ScriptedLLM(list(script or []), model="m1"),
        tools=list(tools or []),
        permission=Permission(allow_all=True),
        session_log=SessionLog(sid),
        memory_config=_NO_MEMORY,
    )


def test_fork_at_copies_prefix_preserves_lineage_and_leaves_parent_untouched(tmp_path):
    agent = _agent("parent", [LLMResponse(content="answer one", finish_reason="stop")])
    assert agent.chat("hello") == "answer one"
    session.save_session(agent.messages, "m1", "parent", cwd=str(tmp_path))
    mark_seq = agent.add_mark("cp", "note")

    parent_json = (session.SESSIONS_DIR / "parent.json").read_bytes()
    parent_log = (session.SESSIONS_DIR / "parent.jsonl").read_bytes()
    parent_records = SessionLog("parent").records()

    child = session.fork_at("parent", mark_seq, branch_name="cp", model="m1", cwd=str(tmp_path))
    assert child != "parent"

    child_log = SessionLog(child)
    child_records = child_log.records()
    prefix = [r for r in child_records if r["seq"] <= mark_seq]
    assert prefix == [r for r in parent_records if r["seq"] <= mark_seq]
    assert [r["seq"] for r in prefix] == [r["seq"] for r in parent_records if r["seq"] <= mark_seq]

    branch = child_records[-1]
    assert branch["kind"] == "event" and branch["event"] == "branch"
    assert branch["seq"] == mark_seq + 1
    assert branch["parent_session"] == "parent"
    assert branch["parent_seq"] == mark_seq
    assert branch["branch_name"] == "cp"

    saved = session.read_session(child)
    assert saved.parent_session == "parent"
    assert saved.parent_seq == mark_seq
    assert saved.branch_name == "cp"
    assert saved.branched_at
    assert saved.usage is None
    assert saved.cwd == str(tmp_path)

    assert (session.SESSIONS_DIR / "parent.json").read_bytes() == parent_json
    assert (session.SESSIONS_DIR / "parent.jsonl").read_bytes() == parent_log

    session.delete_session(session.read_session("parent"))
    assert SessionLog(child).records()
    assert session.read_session(child).parent_session == "parent"


def test_child_chat_continues_at_branch_turn_without_duplicate_mark(tmp_path):
    agent = _agent("parent", [LLMResponse(content="response", finish_reason="stop")])
    agent.chat("turn one")
    session.save_session(agent.messages, "m1", "parent", cwd=str(tmp_path))
    turn_mark = next(m for m in SessionLog("parent").marks() if m["name"] == "turn-1")
    child = session.fork_at("parent", turn_mark["seq"], model="m1", cwd=str(tmp_path))

    child_agent = _agent(child, [LLMResponse(content="fresh reply", finish_reason="stop")])
    assert child_agent.messages == []
    assert child_agent.chat("new question") == "fresh reply"

    log = SessionLog(child)
    assert [t["turn"] for t in log.turns()] == [1]
    assert [m["name"] for m in log.marks() if m["name"] == "turn-1"] == ["turn-1"]
    assert [r["content"] for r in log.records() if r.get("role") == "user"] == ["new question"]


def test_fork_filters_session_memory_and_copies_checkpoint_prefix(tmp_path):
    f1 = tmp_path / "f1.txt"
    f2 = tmp_path / "f2.txt"
    f1.write_text("old1\n", encoding="utf-8")
    f2.write_text("old2\n", encoding="utf-8")
    agent = _agent("parent", [
        LLMResponse(content="", tool_calls=[ToolCall(
            id="w1", name="write_file", arguments={"file_path": str(f1), "content": "new1\n"},
        )], finish_reason="tool_calls"),
        LLMResponse(content="done1", finish_reason="stop"),
        LLMResponse(content="", tool_calls=[ToolCall(
            id="w2", name="write_file", arguments={"file_path": str(f2), "content": "new2\n"},
        )], finish_reason="tool_calls"),
        LLMResponse(content="done2", finish_reason="stop"),
    ], tools=[WriteFileTool()])
    agent.chat("one")
    agent.chat("two")
    session.save_session(agent.messages, "m1", "parent", cwd=str(tmp_path))
    mark2 = next(m for m in SessionLog("parent").marks() if m["name"] == "turn-2")

    store = SessionMemoryStore("parent")
    store.add("early fact", created=mark2["seq"], source=3)
    store.add("late fact", created=mark2["seq"] + 1, source=3)

    child = session.fork_at("parent", mark2["seq"], model="m1", cwd=str(tmp_path))
    child_memory = SessionMemoryStore(child).load_text()
    assert "early fact" in child_memory and "late fact" not in child_memory

    child_entries = checkpoints.pending_entries(session_id=child)
    child_paths = {entry["path"] for entry in child_entries}
    assert str(f1.resolve()) in child_paths
    assert str(f2.resolve()) not in child_paths
    assert all(entry["seq"] <= mark2["seq"] for entry in child_entries)
    parent_paths = {entry["path"] for entry in checkpoints.pending_entries(session_id="parent")}
    assert {str(f1.resolve()), str(f2.resolve())} <= parent_paths

    messages = checkpoints.rollback_after("parent", mark2["seq"])
    assert len(messages) == 1 and "Restored" in messages[0]
    assert f1.read_text(encoding="utf-8") == "new1\n"
    assert f2.read_text(encoding="utf-8") == "old2\n"


def test_rollback_after_keeps_conflicting_file_and_reports(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    agent = _agent("parent", [
        LLMResponse(content="", tool_calls=[ToolCall(
            id="w1", name="write_file", arguments={"file_path": str(target), "content": "new\n"},
        )], finish_reason="tool_calls"),
        LLMResponse(content="done", finish_reason="stop"),
    ], tools=[WriteFileTool()])
    agent.chat("edit")
    mark_seq = next(m["seq"] for m in SessionLog("parent").marks() if m["name"] == "turn-1")

    target.write_text("manual\n", encoding="utf-8")
    messages = checkpoints.rollback_after("parent", mark_seq)
    assert len(messages) == 1 and "Skipped" in messages[0]
    assert target.read_text(encoding="utf-8") == "manual\n"
    assert checkpoints.pending() == 1

    target.write_text("new\n", encoding="utf-8")
    messages = checkpoints.rollback_after("parent", mark_seq)
    assert len(messages) == 1 and "Restored" in messages[0]
    assert target.read_text(encoding="utf-8") == "old\n"
    assert checkpoints.pending() == 0


def test_branch_restores_runtime_state_and_attach_resets_guard_rails(tmp_path):
    old_cwd = get_tracked_cwd()
    try:
        agent = Agent(
            llm=ScriptedLLM([], model="m1"),
            tools=[TodoWriteTool()],
            session_log=SessionLog("parent"),
            memory_config=_NO_MEMORY,
        )
        agent.plan_mode = True
        agent._todo._tasks = [{"content": "task", "status": "in_progress"}]
        set_tracked_cwd(str(tmp_path))
        agent.persist_runtime()
        mark_seq = agent.add_mark("cp", "")
        session.save_session([], "m1", "parent", cwd=str(tmp_path))

        child = session.fork_at("parent", mark_seq, model="m1", cwd=str(tmp_path))
        restored = Agent(
            llm=ScriptedLLM([], model="m1"),
            tools=[TodoWriteTool()],
            session_log=SessionLog(child),
            memory_config=_NO_MEMORY,
        )
        assert restored.plan_mode is True
        assert restored._todo.render() == "1. [in_progress] task"
        assert get_tracked_cwd() == str(tmp_path)

        empty_child = session.fork_at("parent", 1, model="m1", cwd=str(tmp_path))
        restored.attach_session(empty_child)
        assert restored.plan_mode is False
        assert restored._todo._tasks == []
        assert get_tracked_cwd() is None
    finally:
        set_tracked_cwd(old_cwd)


def test_repl_rewind_creates_branch_and_switches(tmp_path, monkeypatch, capsys):
    f = tmp_path / "a.txt"
    f.write_text("old\n", encoding="utf-8")
    agent = _agent("repl", [
        LLMResponse(content="", tool_calls=[ToolCall(
            id="w1", name="write_file", arguments={"file_path": str(f), "content": "new\n"},
        )], finish_reason="tool_calls"),
        LLMResponse(content="wrote", finish_reason="stop"),
    ], tools=[WriteFileTool()])
    config = Config(model="m1", api_key="x", memory=_NO_MEMORY)
    repl_with(monkeypatch, agent, ["change", "/checkpoint cp", "/rewind cp", "y", "quit"], config=config)
    out = capsys.readouterr().out

    assert "Switched to branch" in out
    child = agent.session_log.session_id
    assert child != "repl"
    saved = session.read_session(child)
    assert saved.parent_session == "repl"
    assert saved.branch_name == "cp"
    assert any(m.get("content") == "wrote" for m in saved.messages)


def test_repl_rewind_files_rolls_back_and_branch_undo_is_isolated(tmp_path, monkeypatch, capsys):
    f = tmp_path / "a.txt"
    f.write_text("old\n", encoding="utf-8")
    agent = _agent("repl", [
        LLMResponse(content="", tool_calls=[ToolCall(
            id="w1", name="write_file", arguments={"file_path": str(f), "content": "new\n"},
        )], finish_reason="tool_calls"),
        LLMResponse(content="wrote", finish_reason="stop"),
    ], tools=[WriteFileTool()])
    config = Config(model="m1", api_key="x", memory=_NO_MEMORY)
    repl_with(monkeypatch, agent, ["change", "quit"], config=config)
    capsys.readouterr()
    assert f.read_text(encoding="utf-8") == "new\n"
    mark = next(m for m in SessionLog("repl").marks() if m["name"] == "turn-1")

    repl_with(monkeypatch, agent, [f"/rewind {mark['seq']} --files", "y", "quit"], config=config)
    out = capsys.readouterr().out
    assert "Restored" in out
    assert "Bash side effects are not reversible." in out
    assert f.read_text(encoding="utf-8") == "old\n"
    assert agent.session_log.session_id != "repl"

    repl_with(monkeypatch, agent, ["/undo", "quit"], config=config)
    assert "Nothing to undo." in capsys.readouterr().out
