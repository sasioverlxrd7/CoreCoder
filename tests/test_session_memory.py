"""Tests for session-scoped working memory and dream promotion."""

from __future__ import annotations

import json

import pytest

from quillcoder import session
from quillcoder import session_memory as sm_module
from quillcoder.agent import Agent
from quillcoder.demo import ScriptedLLM
from quillcoder.dream import maybe_dream
from quillcoder.llm import LLMResponse, ToolCall
from quillcoder.memory import MemoryConfig
from quillcoder.session_log import SessionLog
from quillcoder.session_memory import SessionMemoryStore
from quillcoder.tools.agent import AgentTool
from quillcoder.tools.session_memory import SessionMemoryTool

_NO_MEMORY = MemoryConfig(enabled=False)


@pytest.fixture(autouse=True)
def isolated_sessions(tmp_path, monkeypatch):
    root = tmp_path / "sessions"
    monkeypatch.setattr(session, "SESSIONS_DIR", root)
    return root


def test_store_entry_format_update_delete_and_validation(monkeypatch):
    store = SessionMemoryStore("s1")
    entry = store.add("user prefers tabs", created=12, source=4)
    assert entry.id.startswith("s_")
    assert entry.render() == f"- [{entry.id}] created=#12 (source: #4) user prefers tabs"
    path = session.SESSIONS_DIR / "s1.session_memory.md"
    assert path.read_text(encoding="utf-8") == entry.render() + "\n"
    journal = session.SESSIONS_DIR / "s1.session_memory.jsonl"
    assert json.loads(journal.read_text(encoding="utf-8").splitlines()[0])["op"] == "add"

    with pytest.raises(ValueError, match="duplicate"):
        store.add("user prefers tabs", created=13)
    with pytest.raises(ValueError, match="single"):
        store.add("line1\nline2", created=1)
    with pytest.raises(ValueError, match="300"):
        store.add("x" * 301, created=1)
    with pytest.raises(ValueError, match="unknown"):
        store.update("s_missing", text="x")
    with pytest.raises(ValueError, match="unknown"):
        store.delete("s_missing")

    updated = store.update(entry.id, text="user prefers spaces")
    assert updated.created == 12 and updated.source == 4
    assert store.entries()[0].text == "user prefers spaces"
    updated = store.update(entry.id, source=7)
    assert updated.text == "user prefers spaces" and updated.source == 7

    monkeypatch.setattr(sm_module, "HARD_BYTES", 200)
    store.add("a" * 100, created=1)
    with pytest.raises(ValueError, match="hard limit"):
        store.add("b" * 100, created=1)

    store.delete(entry.id)
    assert len(store.entries()) == 1


def test_session_memory_tool_add_update_delete_and_source_validation():
    agent = Agent(
        llm=ScriptedLLM([
            LLMResponse(content="", tool_calls=[ToolCall(
                id="m1", name="session_memory", arguments={"op": "add", "text": "fact", "source": 3},
            )], finish_reason="tool_calls"),
            LLMResponse(content="ok", finish_reason="stop"),
        ], model="m1"),
        tools=[SessionMemoryTool()],
        session_log=SessionLog("s1"),
        memory_config=_NO_MEMORY,
    )
    assert agent.chat("remember") == "ok"
    log = SessionLog("s1")
    assistant = next(r for r in log.records() if r.get("role") == "assistant" and r.get("tool_calls"))
    user = next(r for r in log.records() if r.get("role") == "user")
    entries = SessionMemoryStore("s1").entries()
    assert len(entries) == 1
    assert entries[0].created == assistant["seq"]
    assert entries[0].source == user["seq"]

    tool = agent._tool_by_name["session_memory"]
    assert "Updated" in tool.execute(op="update", id=entries[0].id, text="fact two")
    kept = SessionMemoryStore("s1").entries()[0]
    assert kept.text == "fact two" and kept.source == user["seq"]
    assert "Error" in tool.execute(op="update", id=entries[0].id, source=1)
    assert "Error" in tool.execute(op="add", text="fact two")
    assert "Error" in tool.execute(op="add", text="bad\nline")
    assert "Error" in tool.execute(op="delete", id="s_missing")
    assert "Error" in tool.execute(op="nope")
    assert "Deleted" in tool.execute(op="delete", id=entries[0].id)
    assert SessionMemoryStore("s1").entries() == []


def test_session_memory_injection_priority_and_refresh(tmp_path):
    memory_file = tmp_path / "memory.md"
    memory_file.write_text("# QuillCoder Memory\nglobal fact\n", encoding="utf-8")
    store = SessionMemoryStore("s1")
    store.add("session fact", created=1, source=1)
    config = MemoryConfig(enabled=True, path=memory_file, min_tokens=1)
    agent = Agent(
        llm=ScriptedLLM([LLMResponse(content="ok", finish_reason="stop")], model="m1"),
        tools=[SessionMemoryTool()],
        session_log=SessionLog("s1"),
        memory_config=config,
    )
    system = agent._full_messages()[0]["content"]
    assert "# Session memory" in system and "session fact" in system
    assert "# Long-term memory" in system and "global fact" in system
    assert system.index("# Session memory") < system.index("# Long-term memory")
    overhead_before = agent.context.overhead_tokens

    store.add("second fact", created=2, source=1)
    assert agent.chat("hi") == "ok"
    system = agent._full_messages()[0]["content"]
    assert "second fact" in system
    assert agent.context.overhead_tokens > overhead_before


def test_session_memory_tool_is_main_agent_only():
    agent_tool = AgentTool()
    Agent(
        llm=ScriptedLLM([], model="m1"),
        tools=[agent_tool, SessionMemoryTool()],
        memory_config=_NO_MEMORY,
    )
    child = agent_tool._new_subagent()
    research = agent_tool._new_subagent(mode="research")
    assert "session_memory" not in [t.name for t in child.tools]
    assert "session_memory" not in [t.name for t in research.tools]


class _CaptureLLM:
    model = "dream-model"

    def __init__(self, reply: str):
        self.reply = reply
        self.seen: list[list[dict]] = []

    def chat(self, messages, **kwargs):
        self.seen.append(messages)
        return LLMResponse(content=self.reply, finish_reason="stop")


def test_dream_promotes_session_memory_candidate_into_global_memory(tmp_path):
    sid = "s1"
    records = [
        {"seq": 1, "kind": "meta", "schema_version": 2, "ts": 1.0},
        {"seq": 2, "kind": "mark", "name": "turn-1", "note": "", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 3, "kind": "chat", "role": "user", "content": "question", "turn": 1, "step": 0, "ts": 1.0},
        {"seq": 4, "kind": "event", "event": "step_start", "turn": 1, "step": 1,
         "model": "m", "fold_seq": 0, "context_hash": "x", "ts": 1.0},
        {"seq": 5, "kind": "chat", "role": "assistant", "content": "answer", "turn": 1, "step": 1, "ts": 1.0},
        {"seq": 6, "kind": "event", "event": "step_end", "turn": 1, "step": 1,
         "status": "completed", "ts": 1.0},
        {"seq": 7, "kind": "event", "event": "turn_end", "turn": 1, "step": 1,
         "status": "completed", "ts": 1.0},
    ]
    session.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    (session.SESSIONS_DIR / f"{sid}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8",
    )
    SessionMemoryStore(sid).add("durable preference", created=5, source=3)

    memory_file = tmp_path / "memory.md"
    config = MemoryConfig(enabled=True, min_tokens=1, path=memory_file)
    llm = _CaptureLLM(json.dumps({"ops": [{
        "op": "add",
        "text": "durable preference",
        "source": {"session": sid, "seq": 3},
    }]}))
    agent = Agent(
        llm=llm,
        tools=[],
        session_log=SessionLog(sid),
        memory_config=config,
    )
    report = maybe_dream(agent, force=True)
    assert not report.errors and len(report.applied) == 1
    text = memory_file.read_text(encoding="utf-8")
    assert f"(source: {sid}#3," in text
    assert "durable preference" in text
    assert "SESSION MEMORY CANDIDATES" in llm.seen[0][1]["content"]
    assert "durable preference" in llm.seen[0][1]["content"]
    assert SessionLog(sid).state()["memory"]["dream_seq"] == 5
