"""Append-only per-session transcript log.

The log is the authoritative record of a session: one JSON object per line,
with a strictly increasing per-session ``seq``. Nothing is ever rewritten or
deleted. Everything the model sees is a *view* derived from this log:

* View A (messages sent to the LLM) is built by ContextManager from the last
  ``state`` record's ``context.fold_seq`` plus the records after it.
* View B (long-term memory) is built by dream from each session's
  ``memory.dream_seq`` cursor.
* A future checkpoint is just a named seq bookmark.

Record kinds:
  meta      - first record of a fresh log, carrying ``schema_version``
  chat      - ordinary conversation messages (user / assistant / tool)
  internal  - tool results produced by read_history; visible in the view but
              filtered out of dream input so lookups don't pollute memory
  event     - control events (step_start, tool_start, step_end, turn_end,
              branch); never shown to the model or consumed by dream
  mark      - named checkpoint/bookmark (name, note, turn, step)
  state     - derived-state snapshots (fold cursor, summary, dream cursor,
              runtime state)
  subagent  - sub-agent conversation records kept out of the parent's view

Every ordinary record carries integer ``turn`` and ``step`` fields so the log
can be projected into turns (a user request/answer) and steps (one model call
plus the tools it triggered).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

SCHEMA_VERSION = 2

META = "meta"
CHAT = "chat"
INTERNAL = "internal"
SUBAGENT = "subagent"
STATE = "state"
EVENT = "event"
MARK = "mark"
# subagent records live in the same log for audit but are kept out of the
# parent's view, otherwise a child's turns would interleave between a parent
# assistant tool_call and its tool result and break API pairing
_VIEW_KINDS = (CHAT, INTERNAL)
_DIGEST_KINDS = (CHAT, INTERNAL, SUBAGENT)
_STATE_SECTIONS = ("context", "memory", "runtime")


def _sessions_dir() -> Path:
    # resolved lazily so monkeypatching session.SESSIONS_DIR still works
    from . import session

    return session.SESSIONS_DIR


def _session_id(session_id: str) -> str:
    from .session import _normalize_session_id

    return _normalize_session_id(session_id)


def build_digest(record: dict, seq: int | None = None) -> str:
    """Compact, deterministic rendering of a record for dream and previews."""
    role = record.get("role")
    content = record.get("content")
    text = content if isinstance(content, str) else ""
    if role == "user":
        return text[:2000]
    if role == "assistant":
        parts = []
        if text.strip():
            parts.append(text.strip()[:1500])
        names = []
        for call in record.get("tool_calls") or []:
            if isinstance(call, dict):
                name = (call.get("function") or {}).get("name")
                if isinstance(name, str) and name:
                    names.append(name)
        if names:
            parts.append(f"[called tools: {', '.join(names)}]")
        return " ".join(parts)[:2000]
    if role == "tool":
        name = record.get("tool_name") or "tool"
        first = text.strip().splitlines()[0][:160] if text.strip() else ""
        ref = f", ref=#{seq}" if seq is not None else ""
        return f"{name}: {first} ({len(text)} chars{ref})"[:2000]
    return text[:500]


def record_to_message(record: dict) -> dict:
    """Convert a log record into a message dict for the working view.

    Private ``_``-prefixed keys are stripped before the message is sent to the
    provider; they exist so the compactor can map messages back to seqs.
    """
    message: dict = {"role": record.get("role"), "content": record.get("content")}
    if record.get("tool_calls"):
        message["tool_calls"] = record["tool_calls"]
    if record.get("tool_call_id"):
        message["tool_call_id"] = record["tool_call_id"]
    if record.get("reasoning_content") is not None:
        message["reasoning_content"] = record["reasoning_content"]
    if isinstance(record.get("seq"), int):
        message["_seq"] = record["seq"]
    if record.get("kind") == INTERNAL or record.get("tool_name") == "read_history":
        message["_no_snip"] = True
    return message


def strip_private(messages: list[dict]) -> list[dict]:
    """Drop private ``_``-prefixed keys before sending messages to the API."""
    return [
        {k: v for k, v in message.items() if not (isinstance(k, str) and k.startswith("_"))}
        for message in messages
    ]


class SessionLog:
    """Persistent (or in-memory) append-only record log for one session."""

    def __init__(self, session_id: str, *, path: Path | None = None, persistent: bool = True):
        self.session_id = _session_id(session_id) if persistent else session_id
        if path is not None:
            self.path: Path | None = path
        elif persistent:
            self.path = _sessions_dir() / f"{self.session_id}.jsonl"
        else:
            self.path = None
        self._records: list[dict] = []
        self._by_seq: dict[int, dict] = {}
        self._next_seq = 1
        self._lock = threading.RLock()
        self._load()

    @classmethod
    def ephemeral(cls, session_id: str = "ephemeral") -> "SessionLog":
        """An in-memory log that never touches disk (library/test default)."""
        return cls(session_id, persistent=False)

    # -- persistence -----------------------------------------------------

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a torn tail line is skipped, never rewritten
            if not isinstance(record, dict) or not isinstance(record.get("seq"), int):
                continue
            if record["seq"] in self._by_seq:
                continue
            self._records.append(record)
            self._by_seq[record["seq"]] = record
            self._next_seq = max(self._next_seq, record["seq"] + 1)

    def exists(self) -> bool:
        return self.path is not None and self.path.exists()

    def touch(self) -> None:
        """Create an empty persistent log file (needed for empty sessions)."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def unlink(self) -> None:
        if self.path is not None:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    def _write_line(self, record: dict) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()

    # -- writing ---------------------------------------------------------

    def append(self, record: dict) -> int:
        """Append one record, assigning its seq. Returns the seq."""
        with self._lock:
            if not self._records:
                # a fresh log always opens with a schema marker; legacy logs
                # loaded from disk keep their original shape (append-only)
                meta = {
                    "kind": META,
                    "schema_version": SCHEMA_VERSION,
                    "seq": self._next_seq,
                    "ts": time.time(),
                }
                self._write_line(meta)
                self._records.append(meta)
                self._by_seq[meta["seq"]] = meta
                self._next_seq += 1
            stored = {k: v for k, v in record.items() if not str(k).startswith("_")}
            stored["seq"] = self._next_seq
            stored.setdefault("ts", time.time())
            stored.setdefault("kind", CHAT)
            if stored["kind"] in _DIGEST_KINDS and not stored.get("digest"):
                stored["digest"] = build_digest(stored, stored["seq"])
            self._write_line(stored)
            self._records.append(stored)
            self._by_seq[stored["seq"]] = stored
            self._next_seq += 1
            return stored["seq"]

    def append_state(
        self, *, context: dict | None = None, memory: dict | None = None,
        runtime: dict | None = None,
    ) -> int:
        record: dict = {"kind": STATE}
        if context is not None:
            record["context"] = context
        if memory is not None:
            record["memory"] = memory
        if runtime is not None:
            record["runtime"] = runtime
        return self.append(record)

    def seed_from_messages(self, messages: list[dict]) -> None:
        """Seed a fresh log from a plain message list (legacy import, fork, API save)."""
        with self._lock:
            if self._records:
                return
            from .context import ContextManager

            start = 0
            if ContextManager.has_summary_prefix(messages):
                head = messages[0].get("content") if isinstance(messages[0].get("content"), str) else ""
                marker = "collapse" if head.startswith(ContextManager._COLLAPSE_MARKER) else "compress"
                prefix = ContextManager._COLLAPSE_MARKER if marker == "collapse" else ContextManager._SUMMARY_MARKER
                summary = head[len(prefix):].lstrip("\n")
                self.append_state(context={"fold_seq": 0, "summary": summary, "marker": marker})
                start = 2
            pending_calls: dict[str, str] = {}
            for message in messages[start:]:
                if not isinstance(message, dict):
                    continue
                role = message.get("role")
                if not isinstance(role, str) or not role:
                    continue
                record: dict = {"kind": CHAT, "role": role, "content": message.get("content")}
                if message.get("tool_calls"):
                    record["tool_calls"] = message["tool_calls"]
                    for call in message["tool_calls"]:
                        if isinstance(call, dict) and isinstance(call.get("id"), str):
                            name = (call.get("function") or {}).get("name")
                            pending_calls[call["id"]] = name if isinstance(name, str) else ""
                if message.get("tool_call_id"):
                    record["tool_call_id"] = message["tool_call_id"]
                    name = pending_calls.get(message["tool_call_id"])
                    if name:
                        record["tool_name"] = name
                if message.get("reasoning_content") is not None:
                    record["reasoning_content"] = message["reasoning_content"]
                self.append(record)

    def backfill_pending(self) -> int:
        """Answer dangling tool calls in the log so a resumed view is API-valid."""
        with self._lock:
            answered: set[str] = set()
            pending: list[tuple[str, str, object, object]] = []
            for record in self._records:
                if record.get("kind") != CHAT:
                    continue
                role = record.get("role")
                if role == "assistant" and record.get("tool_calls"):
                    pending = []
                    for call in record.get("tool_calls") or []:
                        if not isinstance(call, dict):
                            continue
                        call_id = call.get("id")
                        if isinstance(call_id, str) and call_id:
                            name = (call.get("function") or {}).get("name")
                            pending.append((
                                call_id, name if isinstance(name, str) else "",
                                record.get("turn"), record.get("step"),
                            ))
                elif role == "tool" and isinstance(record.get("tool_call_id"), str):
                    answered.add(record["tool_call_id"])
            added = 0
            for call_id, name, turn, step in pending:
                if call_id in answered:
                    continue
                record: dict = {
                    "kind": CHAT,
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": "[interrupted]",
                    "status": "interrupted",
                    "duration_ms": 0,
                }
                if name:
                    record["tool_name"] = name
                if isinstance(turn, int) and not isinstance(turn, bool):
                    record["turn"] = turn
                if isinstance(step, int) and not isinstance(step, bool):
                    record["step"] = step
                self.append(record)
                added += 1
            return added

    # -- reading ---------------------------------------------------------

    @property
    def last_seq(self) -> int:
        return self._records[-1]["seq"] if self._records else 0

    def records(
        self, *, kind: str | None = None, turn: int | None = None, step: int | None = None,
    ) -> list[dict]:
        """All records, optionally filtered by kind / turn / step."""
        with self._lock:
            result = list(self._records)
        if kind is not None:
            result = [r for r in result if r.get("kind") == kind]
        if turn is not None:
            result = [r for r in result if r.get("turn") == turn]
        if step is not None:
            result = [r for r in result if r.get("step") == step]
        return result

    def get(self, seq: int) -> dict | None:
        with self._lock:
            return self._by_seq.get(seq)

    def iter_records(self, start: int = 1, end: int | None = None) -> list[dict]:
        with self._lock:
            return [
                r for r in self._records
                if r["seq"] >= start and (end is None or r["seq"] <= end)
            ]

    def records_since(self, cursor: int, kinds: tuple[str, ...] | None = _VIEW_KINDS) -> list[dict]:
        with self._lock:
            return [
                r for r in self._records
                if r["seq"] > cursor and (kinds is None or r.get("kind") in kinds)
            ]

    # -- turn / step projections -----------------------------------------

    @staticmethod
    def _main_record(record: dict) -> bool:
        return record.get("kind") not in (META, STATE, SUBAGENT)

    def turns(self) -> list[dict]:
        """Project the log into turns (one user request + the agent loop)."""
        info: dict[int, dict] = {}
        with self._lock:
            records = list(self._records)
        for record in records:
            if not self._main_record(record):
                continue
            turn = record.get("turn")
            if not isinstance(turn, int) or isinstance(turn, bool):
                continue
            kind = record.get("kind")
            # marks are bookmarks, not evidence that a turn happened
            if kind == MARK:
                continue
            entry = info.get(turn)
            if entry is None:
                entry = {
                    "turn": turn,
                    "start_seq": record["seq"],
                    "end_seq": record["seq"],
                    "status": "open",
                    "steps": 0,
                }
                info[turn] = entry
            entry["end_seq"] = record["seq"]
            if kind == EVENT and record.get("event") == "step_start":
                step = record.get("step")
                if isinstance(step, int):
                    entry["steps"] = max(entry["steps"], step)
            if kind == EVENT and record.get("event") == "turn_end":
                entry["status"] = record.get("status") or "completed"
        return [info[key] for key in sorted(info)]

    def steps(self, turn: int) -> list[dict]:
        """Project one turn into steps (one model call + its tool calls)."""
        info: dict[int, dict] = {}
        with self._lock:
            records = list(self._records)
        for record in records:
            if not self._main_record(record) or record.get("turn") != turn:
                continue
            step = record.get("step")
            if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
                continue
            entry = info.get(step)
            if entry is None:
                entry = {
                    "turn": turn, "step": step, "start_seq": record["seq"],
                    "end_seq": record["seq"], "status": "open", "model": None,
                }
                info[step] = entry
            entry["end_seq"] = record["seq"]
            if record.get("kind") == EVENT and record.get("event") == "step_start":
                entry["model"] = record.get("model")
            if record.get("kind") == EVENT and record.get("event") == "step_end":
                entry["status"] = record.get("status") or "completed"
        return [info[key] for key in sorted(info)]

    def records_in(self, turn: int, step: int | None = None) -> list[dict]:
        """Records belonging to one turn (optionally one step), in log order."""
        with self._lock:
            records = list(self._records)
        return [
            r for r in records
            if self._main_record(r) and r.get("turn") == turn
            and (step is None or r.get("step") == step)
        ]

    def marks(self) -> list[dict]:
        """Named bookmarks in seq order."""
        with self._lock:
            return [
                r for r in self._records
                if r.get("kind") == MARK
            ]

    def next_turn(self) -> int:
        """Next turn number (marks alone do not consume a turn number)."""
        highest = 0
        with self._lock:
            for record in self._records:
                if not self._main_record(record) or record.get("kind") == MARK:
                    continue
                turn = record.get("turn")
                if isinstance(turn, int) and not isinstance(turn, bool):
                    highest = max(highest, turn)
        return highest + 1

    def state(self) -> dict:
        """Merge every state snapshot; later snapshots win per field."""
        return self.state_at(self.last_seq)

    def state_at(self, seq: int) -> dict:
        """Merge state snapshots with record seq <= seq."""
        merged: dict = {section: {} for section in _STATE_SECTIONS}
        with self._lock:
            records = list(self._records)
        for record in records:
            if record["seq"] > seq or record.get("kind") != STATE:
                continue
            for section in _STATE_SECTIONS:
                value = record.get(section)
                if isinstance(value, dict):
                    merged[section].update(value)
        return merged
