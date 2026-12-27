"""Unclosed-span inspection for crash recovery.

The log is a sequence of interleaved spans:

    turn  - one user request and the agent loop that answers it
    step  - one model call plus every tool call it triggered
    record- one log line (chat / tool / event / ...)

A crashed process always leaves the *last* turn without a ``turn_end`` event.
Its tail shape tells us exactly where execution stopped, and therefore which
side effects may or may not have happened. Nothing here mutates the log.
"""

from __future__ import annotations

from .session_log import CHAT, EVENT, INTERNAL, SUBAGENT, SessionLog


def _main_turn_records(log: SessionLog, turn: int) -> list[dict]:
    return [
        r for r in log.records_in(turn)
        if r.get("kind") in (CHAT, INTERNAL, EVENT) and r.get("kind") != SUBAGENT
    ]


def _last_turn_is_open(log: SessionLog) -> dict | None:
    turns = log.turns()
    if not turns:
        return None
    last = turns[-1]
    if last.get("status") != "open":
        return None
    return last


def inspect_open_turn(log: SessionLog) -> dict | None:
    """Describe the last turn if it has no ``turn_end`` event, else None."""
    last = _last_turn_is_open(log)
    if last is None:
        return None
    turn = last["turn"]
    records = _main_turn_records(log, turn)
    if not any(r.get("kind") == CHAT and r.get("role") == "user" for r in records):
        # crashed between the auto mark and the user record: nothing to resume
        return None

    events = [r for r in records if r.get("kind") == EVENT]
    step_starts = {
        r.get("step"): r for r in events
        if r.get("event") == "step_start" and isinstance(r.get("step"), int)
    }
    step_ends = {
        r.get("step"): r for r in events
        if r.get("event") == "step_end" and isinstance(r.get("step"), int)
    }
    assistants = {
        r.get("step"): r for r in records
        if r.get("kind") == CHAT and r.get("role") == "assistant"
        and isinstance(r.get("step"), int)
    }
    results = {
        r.get("tool_call_id"): r for r in records
        if r.get("kind") in (CHAT, INTERNAL) and r.get("role") == "tool"
        and isinstance(r.get("tool_call_id"), str)
    }
    starts = {
        r.get("tool_call_id"): r for r in events
        if r.get("event") == "tool_start" and isinstance(r.get("tool_call_id"), str)
    }
    used_steps = [
        r.get("step") for r in records
        if isinstance(r.get("step"), int) and not isinstance(r.get("step"), bool) and r.get("step") > 0
    ]
    max_step = max(used_steps) if used_steps else 0

    info: dict = {
        "turn": turn,
        "seq": records[-1]["seq"] if records else log.last_seq,
        "records": records,
        "tool_results": results,
        "tool_starts": starts,
        "assistants": assistants,
        "step_ends": step_ends,
        "step_starts": step_starts,
    }

    if not step_starts:
        # user record written, model call not started yet
        info.update(phase="model_pending", step=1, step_started=False,
                    assistant=None, pending_calls=[], max_step=max_step)
        return info

    step = max(step_starts)
    assistant = assistants.get(step)
    info.update(step=step, step_started=True, assistant=assistant, max_step=max_step)

    if assistant is None:
        info.update(phase="model_pending", pending_calls=[])
        return info

    calls = []
    for call in assistant.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id:
            continue
        name = ((call.get("function") or {}).get("name") or "") if isinstance(call.get("function"), dict) else ""
        calls.append((call_id, name))
    pending = [call for call in calls if call[0] not in results]
    info["all_calls"] = calls
    if not calls:
        info.update(phase="final_pending_close", pending_calls=[])
    elif pending:
        info.update(phase="tools_pending", pending_calls=pending)
    else:
        info.update(
            phase="results_complete",
            pending_calls=[],
            step_end_missing=step not in step_ends,
        )
    return info


def resume_status(log: SessionLog) -> dict:
    """Compact status for CLI hints and /continue."""
    info = inspect_open_turn(log)
    if info is not None:
        return {
            "open": True,
            "turn": info["turn"],
            "seq": log.last_seq,
            "step": info.get("step"),
            "phase": info.get("phase"),
            "pending_tools": len(info.get("pending_calls") or []),
        }
    turns = log.turns()
    if not turns:
        return {"open": False, "turn": None, "seq": log.last_seq, "status": None, "pending_tools": 0}
    last = turns[-1]
    status = last.get("status")
    return {
        "open": False,
        "turn": last["turn"],
        "seq": log.last_seq,
        "status": None if status == "open" else status,
        "pending_tools": 0,
    }


def marks_for_rewind(log: SessionLog) -> list[dict]:
    """Bookmarks in seq order, including the auto ``turn-N`` marks."""
    marks = []
    for record in log.marks():
        marks.append({
            "seq": record["seq"],
            "name": record.get("name", ""),
            "note": record.get("note", ""),
            "turn": record.get("turn"),
            "step": record.get("step"),
        })
    return marks
