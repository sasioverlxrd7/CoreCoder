"""Per-session working memory written explicitly by the agent.

Unlike the global ``memory.md`` (consolidated by dream) this file is
session-scoped and only changes when the model calls the ``session_memory``
tool. It lives beside the transcript log, never inside it::

    ~/.corecoder/sessions/<id>.session_memory.md
    ~/.corecoder/sessions/<id>.session_memory.jsonl   (audit journal)

Entry format::

    - [s_a1b2c3] created=#12 (source: #4) the fact or decision

``created`` is the log seq of the assistant tool-call that created the entry
(used to filter entries when branching/summarizing at an earlier seq);
``source`` is the optional fact-basis record seq used for provenance and by
dream when promoting a durable fact into global memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

SOFT_BYTES = 2048
HARD_BYTES = 4096
MAX_TEXT_CHARS = 300

_ENTRY_RE = re.compile(
    r"^- \[(?P<id>s_[0-9a-f]{6,})\]\s+created=#(?P<created>\d+)"
    r"(?:\s+\(source:\s*#(?P<source>\d+)\))?\s+(?P<text>.+?)\s*$"
)
_UNSET = object()


def _sessions_dir() -> Path:
    # resolved lazily so monkeypatching session.SESSIONS_DIR still works
    from . import session

    return session.SESSIONS_DIR


@dataclass
class SessionMemoryEntry:
    id: str
    created: int
    source: int | None
    text: str

    def render(self) -> str:
        origin = f" (source: #{self.source})" if self.source is not None else ""
        return f"- [{self.id}] created=#{self.created}{origin} {self.text}"


def parse_entries(lines: list[str]) -> tuple[list[SessionMemoryEntry], list[str]]:
    """Parse known entries; return (entries, unrecognized_lines)."""
    entries: list[SessionMemoryEntry] = []
    unknown: list[str] = []
    for line in lines:
        match = _ENTRY_RE.match(line)
        if not match:
            if line.strip():
                unknown.append(line)
            continue
        raw_source = match.group("source")
        entries.append(SessionMemoryEntry(
            id=match.group("id"),
            created=int(match.group("created")),
            source=int(raw_source) if raw_source is not None else None,
            text=match.group("text").strip(),
        ))
    return entries, unknown


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("text must be a string")  # noqa: TRY004 - tool maps ValueError to a model-facing error
    text = value.strip()
    if not text or "\n" in text or "\r" in text:
        raise ValueError("text must be a single non-empty line")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text exceeds {MAX_TEXT_CHARS} characters")
    return text


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


class SessionMemoryStore:
    def __init__(self, session_id: str, *, path: Path | None = None, persistent: bool = True):
        self.session_id = session_id
        if path is not None:
            self.path: Path | None = Path(path)
        elif persistent:
            from .session import _normalize_session_id

            sid = _normalize_session_id(session_id)
            self.path = _sessions_dir() / f"{sid}.session_memory.md"
        else:
            self.path = None
        self._memory_lines: list[str] = []

    @property
    def journal_path(self) -> Path | None:
        if self.path is None:
            return None
        name = self.path.name.removesuffix(".md")
        return self.path.with_name(name + ".jsonl")

    # -- reading ---------------------------------------------------------

    def _read_lines(self) -> list[str]:
        if self.path is None:
            return list(self._memory_lines)
        try:
            return self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []

    def entries(self) -> list[SessionMemoryEntry]:
        entries, _unknown = parse_entries(self._read_lines())
        return entries

    def load_text(self) -> str:
        return "\n".join(entry.render() for entry in self.entries())

    def size_bytes(self) -> int:
        text = self.load_text()
        return len(text.encode("utf-8")) + (1 if text else 0)

    # -- writing ---------------------------------------------------------

    def _write_lines(self, lines: list[str]) -> None:
        if self.path is None:
            self._memory_lines = list(lines)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        staged = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self.path.parent,
                prefix=".session-memory-", suffix=".tmp", delete=False,
            ) as handle:
                staged = Path(handle.name)
                if lines:
                    handle.write("\n".join(lines) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(staged, self.path)
            staged = None
        finally:
            if staged is not None:
                try:
                    staged.unlink(missing_ok=True)
                except OSError:
                    pass

    def _journal(self, record: dict) -> None:
        journal = self.journal_path
        if journal is None:
            return
        try:
            journal.parent.mkdir(parents=True, exist_ok=True)
            with open(journal, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"ts": time.time(), "session": self.session_id, **record},
                                        ensure_ascii=False) + "\n")
        except OSError:
            pass  # audit loss must not break the memory update

    @staticmethod
    def _check_size(entries: list[SessionMemoryEntry]) -> None:
        rendered = "\n".join(e.render() for e in entries)
        size = len(rendered.encode("utf-8")) + (1 if rendered else 0)
        if size > HARD_BYTES:
            raise ValueError(
                f"session memory would exceed the hard limit of {HARD_BYTES} bytes "
                f"(soft limit {SOFT_BYTES}); update or delete old entries first"
            )

    def _lines_with_unknown_prefix(self) -> tuple[list[SessionMemoryEntry], list[str]]:
        return parse_entries(self._read_lines())

    @staticmethod
    def _render_lines(entries: list[SessionMemoryEntry], unknown: list[str]) -> list[str]:
        # preserve any hand-written lines, entries after them
        return [e.render() for e in entries] + list(unknown)

    def add(self, text: object, created: int, source: int | None = None) -> SessionMemoryEntry:
        if not isinstance(created, int) or isinstance(created, bool) or created < 0:
            raise ValueError("created must be a non-negative seq")
        if source is not None and (
            not isinstance(source, int) or isinstance(source, bool) or source <= 0
        ):
            raise ValueError("source must be a positive seq")
        cleaned = _clean_text(text)
        entries, unknown = self._lines_with_unknown_prefix()
        if any(_normalize(e.text) == _normalize(cleaned) for e in entries):
            raise ValueError("duplicate of an existing session memory")
        existing_ids = {e.id for e in entries}
        digest = hashlib.sha1(f"{created}:{cleaned}".encode()).hexdigest()
        entry_id = f"s_{digest[:6]}"
        counter = 6
        while entry_id in existing_ids and counter < len(digest):
            counter += 1
            entry_id = f"s_{digest[:counter]}"
        entry = SessionMemoryEntry(entry_id, created, source, cleaned)
        candidate = [*entries, entry]
        self._check_size(candidate)
        self._write_lines(self._render_lines(candidate, unknown))
        self._journal({"op": "add", "id": entry_id, "text": cleaned,
                       "created": created, "source": source})
        return entry

    def update(self, entry_id: object, text: object | None = None, source: object = _UNSET) -> SessionMemoryEntry:
        entries, unknown = self._lines_with_unknown_prefix()
        target = next((e for e in entries if e.id == entry_id), None)
        if target is None:
            raise ValueError(f"unknown session memory id {entry_id!r}")
        if text is _UNSET or text is None:
            cleaned = target.text
        else:
            cleaned = _clean_text(text)
        if any(e.id != target.id and _normalize(e.text) == _normalize(cleaned) for e in entries):
            raise ValueError("update duplicates another existing session memory")
        new_source = target.source
        if source is not _UNSET:
            if source is None:
                new_source = None
            elif not isinstance(source, int) or isinstance(source, bool) or source <= 0:
                raise ValueError("source must be a positive seq")
            else:
                new_source = source
        updated = SessionMemoryEntry(target.id, target.created, new_source, cleaned)
        candidate = [updated if e.id == target.id else e for e in entries]
        self._check_size(candidate)
        self._write_lines(self._render_lines(candidate, unknown))
        self._journal({"op": "update", "id": target.id, "text": cleaned,
                       "created": target.created, "source": new_source})
        return updated

    def delete(self, entry_id: object) -> SessionMemoryEntry:
        entries, unknown = self._lines_with_unknown_prefix()
        target = next((e for e in entries if e.id == entry_id), None)
        if target is None:
            raise ValueError(f"unknown session memory id {entry_id!r}")
        candidate = [e for e in entries if e.id != target.id]
        self._write_lines(self._render_lines(candidate, unknown))
        self._journal({"op": "delete", "id": target.id, "text": target.text})
        return target

    # -- branching / deletion --------------------------------------------

    def copy_filtered_to(self, new_session_id: str, max_created: int) -> str:
        """Copy entries created at or before ``max_created`` into a new session."""
        kept = [e for e in self.entries() if e.created <= max_created]
        target = SessionMemoryStore(new_session_id)
        target._write_lines([e.render() for e in kept])
        return new_session_id

    @classmethod
    def forget(cls, session_id: str) -> None:
        """Delete the session memory file and journal for a deleted session."""
        store = cls(session_id)
        for path in (store.path, store.journal_path):
            if path is None:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
