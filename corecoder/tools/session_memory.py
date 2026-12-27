"""session_memory - explicit per-session notes the model maintains itself.

Unlike ``todo_write`` (task checklist) these entries are facts, decisions and
open threads worth carrying through a long session. They are injected into the
system prompt, filtered when branching at an earlier seq and offered to dream
as promotion candidates for the long-term global memory.
"""

from __future__ import annotations

from typing import ClassVar

from .base import Tool


class SessionMemoryTool(Tool):
    name = "session_memory"
    mutating = False
    retry_safe = False
    reversible = False
    description = (
        "Read/write this session's working memory (separate from long-term global memory). "
        "Use add to record a durable fact, decision or open thread for this session; "
        "update or delete an entry by its s_ id. Keep each entry to one line (<=300 chars). "
        "Changes are injected from the next turn onward."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "op": {
                "type": "string",
                "enum": ["add", "update", "delete"],
                "description": "Operation to apply",
            },
            "text": {
                "type": "string",
                "description": "Single-line note text (required for add; optional update text)",
            },
            "id": {
                "type": "string",
                "description": "Entry id (s_...) for update/delete",
            },
            "source": {
                "type": "integer",
                "description": "Optional transcript record seq that supports this note",
            },
        },
        "required": ["op"],
    }

    # set by Agent.__init__; only the main agent exposes this tool
    _agent = None

    def execute(self, op: str, text=None, id=None, source=None) -> str:
        from ..session_memory import SOFT_BYTES

        agent = self._agent
        if agent is None:
            return "Error: session_memory is not bound to a session"
        store = getattr(agent, "session_memory_store", None)
        log = getattr(agent, "session_log", None)
        if store is None or log is None:
            return "Error: no session memory store is available"

        created = getattr(agent, "session_memory_anchor", lambda: log.last_seq)()
        if not isinstance(created, int) or created < 0:
            created = log.last_seq

        if source is not None:
            if not isinstance(source, int) or isinstance(source, bool) or source <= 0:
                return "Error: source must be a positive transcript seq"
            record = log.get(source)
            if record is None or record.get("kind") not in ("chat", "internal"):
                return f"Error: source seq #{source} is not a conversation record in this session"
            if source > created:
                return f"Error: source seq #{source} is after this tool call (#{created})"

        try:
            if op == "add":
                entry = store.add(text, created=created, source=source)
                note = ""
                if store.size_bytes() > SOFT_BYTES:
                    note = (
                        f" Session memory is above its soft limit ({SOFT_BYTES} bytes); "
                        "consider consolidating entries."
                    )
                return f"Added session memory [{entry.id}] created=#{entry.created}.{note}"
            if op == "update":
                if not isinstance(id, str) or not id:
                    return "Error: update requires an entry id"
                if source is None:
                    entry = store.update(id, text=text)
                else:
                    entry = store.update(id, text=text, source=source)
                return f"Updated session memory [{entry.id}]."
            if op == "delete":
                if not isinstance(id, str) or not id:
                    return "Error: delete requires an entry id"
                entry = store.delete(id)
                return f"Deleted session memory [{entry.id}]."
        except ValueError as exc:
            return f"Error: {exc}"
        return f"Error: unknown op {op!r} (use add, update or delete)"
