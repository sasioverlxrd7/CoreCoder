"""read_history — query the authoritative per-session transcript log.

Compressed context keeps compact references like ``ref=#42``; the model uses
this tool to pull the original record (or a range of records) back on demand.
Only ordinary conversation records are exposed; state snapshots and
read_history's own results stay hidden.
"""

from __future__ import annotations

import os
import re
import time
from typing import ClassVar

from .base import Tool

_MAX_RANGE = 20
_DEFAULT_MAX_CHARS = 8000
_HARD_MAX_CHARS = 16000
_LINES_RE = re.compile(r"^(\d+)(?:-(\d+))?$")


def _default_max_chars() -> int:
    raw = os.getenv("CORECODER_HISTORY_READ_MAX_CHARS")
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return min(max(value, 256), _HARD_MAX_CHARS)
        except ValueError:
            pass
    return _DEFAULT_MAX_CHARS


class ReadHistoryTool(Tool):
    name = "read_history"
    mutating = False
    retry_safe = True
    description = (
        "Read the authoritative full transcript of this session. Compressed context "
        "keeps references like ref=#42 for snipped tool outputs and summarized turns; "
        "call this tool with seq=42 (or start/end for a range of up to 20 records) to "
        "retrieve the original content. Long content can be sliced with lines='1-80'."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "seq": {
                "type": "integer",
                "description": "Record number (#N) to read, e.g. 42 for ref=#42",
            },
            "start": {
                "type": "integer",
                "description": "First record number of a range (inclusive); use with end",
            },
            "end": {
                "type": "integer",
                "description": "Last record number of a range (inclusive); use with start",
            },
            "lines": {
                "type": "string",
                "description": "Optional 1-based line range of the content, e.g. '1-80' or '40'",
            },
            "max_chars": {
                "type": "integer",
                "description": "Output cap in characters (default 8000, hard cap 16000)",
            },
        },
    }

    # set by Agent.__init__; sub-agent copies keep pointing at the parent agent
    _agent = None

    def execute(self, seq=None, start=None, end=None, lines=None, max_chars=None) -> str:
        agent = self._agent
        if agent is None:
            return "Error: read_history is not bound to a session"
        log = getattr(agent, "session_log", None)
        if log is None:
            return "Error: no session transcript is available"

        # -- validate arguments -----------------------------------------
        has_seq = seq is not None
        has_range = start is not None or end is not None
        if has_seq == has_range:
            return "Error: provide either seq or start+end (exactly one)"
        if has_seq:
            if not isinstance(seq, int) or isinstance(seq, bool) or seq <= 0:
                return "Error: seq must be a positive integer"
            wanted = [seq]
        else:
            if not isinstance(start, int) or isinstance(start, bool) or start <= 0:
                return "Error: start must be a positive integer"
            if not isinstance(end, int) or isinstance(end, bool) or end < start:
                return "Error: end must be an integer >= start"
            if end - start + 1 > _MAX_RANGE:
                return f"Error: at most {_MAX_RANGE} records per call; narrow the range"
            wanted = list(range(start, end + 1))

        line_range = None
        if lines is not None:
            if not isinstance(lines, str):
                return "Error: lines must look like '1-80'"
            match = _LINES_RE.match(lines.strip())
            if not match:
                return "Error: lines must look like '1-80' or '40'"
            line_start = int(match.group(1))
            line_end = int(match.group(2) or match.group(1))
            if line_start < 1 or line_end < line_start:
                return "Error: lines must be a valid ascending 1-based range"
            line_range = (line_start, line_end)

        if max_chars is None:
            limit = _default_max_chars()
        elif not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
            return "Error: max_chars must be a positive integer"
        else:
            limit = min(max_chars, _HARD_MAX_CHARS)

        # -- collect records --------------------------------------------
        records = []
        for number in wanted:
            record = log.get(number)
            if record is None:
                if has_seq:
                    return f"Error: no record #{number} in this session transcript"
                continue
            if record.get("kind") != "chat":
                if has_seq:
                    return f"Record #{number} is internal state, not part of the conversation transcript."
                continue
            records.append(record)
        if not records:
            return "No conversation records in that range."

        # -- render ------------------------------------------------------
        sections: list[str] = []
        used = 0
        truncated = False
        for record in records:
            block = self._render_record(record, line_range)
            if len(block) + 2 > limit - used:
                remaining = limit - used
                if remaining > 200:
                    sections.append(block[:remaining] + "\n... [output truncated]")
                truncated = True
                break
            sections.append(block)
            used += len(block) + 2

        output = "\n\n".join(sections)
        if truncated:
            last = records[-1]["seq"] if records else wanted[-1]
            output += (
                f"\n\n[truncated at {limit} chars — request fewer records, a narrower "
                f"lines range, or raise max_chars (hard cap {_HARD_MAX_CHARS}); "
                f"last requested seq #{last}]"
            )
        return output

    @staticmethod
    def _render_record(record: dict, line_range: tuple[int, int] | None) -> str:
        seq = record.get("seq")
        role = record.get("role", "?")
        ts = record.get("ts")
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if isinstance(ts, (int, float)) else "?"
        header = f"#{seq} {role} [{when}]"
        if role == "tool" and record.get("tool_name"):
            header += f" tool={record['tool_name']}"
            if record.get("tool_call_id"):
                header += f" call_id={record['tool_call_id']}"
        content = record.get("content")
        text = content if isinstance(content, str) else ""
        lines: list[str] = [header]
        if record.get("tool_calls"):
            for call in record["tool_calls"]:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                name = function.get("name") or "?"
                arguments = function.get("arguments")
                if isinstance(arguments, str) and len(arguments) > 500:
                    arguments = arguments[:500] + "..."
                lines.append(f"  -> {name}({arguments if arguments is not None else ''})")
        if text:
            text_lines = text.splitlines()
            if line_range is not None:
                start, end = line_range
                chosen = text_lines[start - 1:end]
                lines.append("\n".join(chosen) if chosen else f"(no lines {start}-{end}; content has {len(text_lines)} lines)")
                if end < len(text_lines):
                    lines.append(f"... ({len(text_lines)} lines total; lines {start}-{end} shown)")
            else:
                lines.append(text)
        elif role == "assistant" and not record.get("tool_calls"):
            lines.append("(empty)")
        if role == "assistant":
            reasoning = record.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                lines.append("\n[reasoning]\n" + reasoning)
        return "\n".join(lines)
