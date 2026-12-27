"""Session-scoped undo for file mutations.

edit_file and write_file record a checkpoint before touching a file; /undo
pops the latest one and restores the previous bytes (or removes the file if
it did not exist). The stack persists to ~/.corecoder/checkpoints.json so
/undo still reaches back into earlier sessions after a restart. Bash side
effects are not tracked, only the two file-writing tools.
"""

import base64
import json
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

CHECKPOINTS_FILE = Path.home() / ".corecoder" / "checkpoints.json"

@dataclass
class _Checkpoint:
    path: str
    prior: bytes | None
    after: bytes | None = None
    session_id: str | None = None
    call_id: str | None = None
    seq: int | None = None


_stack: list[_Checkpoint] = []
_loaded = False

# bound per tool execution so file mutations can be attributed to one session,
# tool_call_id and log seq without changing the tool signatures
_mutation_ctx: ContextVar[dict | None] = ContextVar("corecoder_mutation_ctx", default=None)


def bind_mutation(session_id=None, call_id=None, seq=None):
    return _mutation_ctx.set({"session_id": session_id, "call_id": call_id, "seq": seq})


def reset_mutation(token) -> None:
    _mutation_ctx.reset(token)


def _current_meta() -> dict:
    ctx = _mutation_ctx.get()
    if not isinstance(ctx, dict):
        return {}
    return {key: value for key, value in ctx.items() if value is not None}


def _encode(data: bytes | None) -> str | None:
    return base64.b64encode(data).decode("ascii") if data is not None else None


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        entries = json.loads(CHECKPOINTS_FILE.read_text(encoding="utf-8"))
        for e in entries:
            prior = e["prior"]
            after = e.get("after")
            _stack.append(_Checkpoint(
                e["path"],
                base64.b64decode(prior) if prior is not None else None,
                base64.b64decode(after) if after is not None else None,
                e.get("session_id"),
                e.get("call_id"),
                e.get("seq"),
            ))
    except (OSError, ValueError, KeyError, TypeError):
        # a missing or corrupt stack just means nothing to undo
        pass


def _save() -> None:
    entries = []
    for c in _stack:
        entry = {"path": c.path, "prior": _encode(c.prior), "after": _encode(c.after)}
        if c.session_id is not None:
            entry["session_id"] = c.session_id
        if c.call_id is not None:
            entry["call_id"] = c.call_id
        if c.seq is not None:
            entry["seq"] = c.seq
        entries.append(entry)
    try:
        CHECKPOINTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CHECKPOINTS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries), encoding="utf-8")
        tmp.replace(CHECKPOINTS_FILE)
    except OSError:
        # undo is a safety net; losing its persistence must not break the edit
        pass


def record(path: Path) -> None:
    """Capture the pre-mutation state of path. Call right before writing."""
    _ensure_loaded()
    _stack.append(_Checkpoint(
        str(path), path.read_bytes() if path.exists() else None, **_current_meta(),
    ))
    _save()


def record_pair(path: Path, prior: bytes | None, after: bytes | None) -> None:
    """Record a completed mutation when the pre- and post-images were
    captured outside ``record()`` (e.g. the write happened in a sandboxed
    child and the runtime never saw the file mid-flight)."""
    _ensure_loaded()
    _stack.append(_Checkpoint(str(path), prior, after, **_current_meta()))
    _save()


def wrote(path: Path, content: bytes) -> None:
    """Record the bytes produced by the mutation that followed record()."""
    _ensure_loaded()
    if _stack and _stack[-1].path == str(path) and _stack[-1].after is None:
        _stack[-1].after = content
        _save()


def _restore_entry(checkpoint: _Checkpoint, p: Path) -> str:
    """Restore one checkpoint's prior image on disk (caller pops the entry)."""
    path_str, prior = checkpoint.path, checkpoint.prior
    if prior is None:
        p.unlink(missing_ok=True)
        return f"Removed {path_str} (created this session)."
    # the parent tree may be gone by now: bash side effects are untracked,
    # so recreate it instead of dying on FileNotFoundError
    recreated = not p.parent.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(prior)
    return f"Restored {path_str}." if not recreated else (
        f"Restored {path_str} (recreated missing parent directories)."
    )


def _conflict_message(checkpoint: _Checkpoint, p: Path) -> str | None:
    if not p.exists():
        return None
    if checkpoint.after is not None and p.read_bytes() != checkpoint.after:
        return (
            f"Skipped {checkpoint.path}: the file changed after the edit. "
            "The checkpoint was kept; review the file before undoing it."
        )
    return None


def undo(session_id: str | None = None) -> str:
    """Restore the most recent checkpoint.

    With ``session_id`` only that session's entries (plus legacy untagged
    ones) are eligible, so a branched session cannot pop its parent's edits.
    """
    _ensure_loaded()
    if session_id is None:
        index = len(_stack) - 1
        if index < 0:
            return "Nothing to undo."
    else:
        index = next(
            (i for i in range(len(_stack) - 1, -1, -1)
             if _stack[i].session_id in (session_id, None)),
            -1,
        )
        if index < 0:
            return "Nothing to undo."
    checkpoint = _stack[index]
    p = Path(checkpoint.path)
    conflict = _conflict_message(checkpoint, p)
    if conflict is not None:
        return conflict
    _stack.pop(index)
    msg = _restore_entry(checkpoint, p)
    _save()
    return msg


def pending() -> int:
    _ensure_loaded()
    return len(_stack)


def pending_entries(session_id: str | None = None) -> list[dict]:
    """Describe pending checkpoints newest first without changing the stack."""
    _ensure_loaded()
    chosen = [
        c for c in _stack
        if session_id is None or c.session_id in (session_id, None)
    ]
    entries = []
    for index, checkpoint in enumerate(reversed(chosen), start=1):
        p = Path(checkpoint.path)
        try:
            if not p.exists():
                state = "missing"
            elif checkpoint.after is not None and p.read_bytes() != checkpoint.after:
                state = "modified"
            else:
                state = "ready"
        except OSError:
            state = "unreadable"
        entry = {
            "index": index,
            "path": checkpoint.path,
            "action": "remove" if checkpoint.prior is None else "restore",
            "state": state,
        }
        if checkpoint.session_id is not None:
            entry["session_id"] = checkpoint.session_id
        if checkpoint.call_id is not None:
            entry["call_id"] = checkpoint.call_id
        if checkpoint.seq is not None:
            entry["seq"] = checkpoint.seq
        entries.append(entry)
    return entries


def rollback_after(session_id: str, seq: int) -> list[str]:
    """Roll back this session's file mutations logged after ``seq``.

    Newest first; entries whose file changed since the edit are skipped and
    kept. Only file tools are tracked - bash side effects cannot be reverted.
    """
    _ensure_loaded()
    eligible = [
        entry for entry in reversed(_stack)
        if entry.session_id == session_id and isinstance(entry.seq, int) and entry.seq > seq
    ]
    messages: list[str] = []
    for entry in eligible:
        index = next((i for i, item in enumerate(_stack) if item is entry), None)
        if index is None:
            continue
        p = Path(entry.path)
        conflict = _conflict_message(entry, p)
        if conflict is not None:
            messages.append(conflict)
            continue
        _stack.pop(index)
        messages.append(_restore_entry(entry, p))
    _save()
    return messages


def copy_prefix_entries(parent_session_id: str, new_session_id: str, max_seq: int) -> int:
    """Attach a copy of the parent's undo entries up to max_seq to a new branch."""
    _ensure_loaded()
    copied = [
        _Checkpoint(e.path, e.prior, e.after, new_session_id, e.call_id, e.seq)
        for e in _stack
        if e.session_id == parent_session_id and isinstance(e.seq, int) and e.seq <= max_seq
    ]
    if copied:
        _stack.extend(copied)
        _save()
    return len(copied)


def clear() -> None:
    global _loaded
    _stack.clear()
    _loaded = True  # the stack is known-empty; don't reload the file we just removed
    try:
        CHECKPOINTS_FILE.unlink(missing_ok=True)
    except OSError:
        pass
