"""Global long-term memory store.

``~/.corecoder/memory.md`` is the canonical, human-readable memory file. Each
remembered fact is one line:

    - [m_a1b2c3] (source: session_xxx#42, 2026-12-26) the fact text

dream never rewrites the whole file. It proposes structured operations
(add / update / delete) which this module validates and applies
deterministically, preserving any hand-written lines. Every accepted or
rejected operation is appended to ``memory_journal.jsonl`` for audit.

All read-modify-write cycles run under ``memory.lock``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

try:  # POSIX; WSL/Linux/macOS. On Windows the lock degrades to a no-op.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

_ENTRY_RE = re.compile(
    r"^- \[(?P<id>m_[0-9a-f]{6,})\]\s+"
    r"\(source:\s*(?P<session>[^#\s]+)#(?P<seq>\d+),\s*(?P<date>\d{4}-\d{2}-\d{2})\)\s+"
    r"(?P<text>.+?)\s*$"
)
_DEFAULT_HEADER = ["# QuillCoder Memory", ""]
_MAX_FACT_CHARS = 300
_OPS = ("add", "update", "delete")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def default_memory_path() -> Path:
    raw = os.getenv("CORECODER_MEMORY_FILE")
    if raw and raw.strip():
        return Path(raw.strip()).expanduser()
    return Path.home() / ".corecoder" / "memory.md"


@dataclass
class MemoryConfig:
    enabled: bool = True
    interval_hours: float = 4.0
    min_tokens: int = 2000
    soft_bytes: int = 8192
    hard_bytes: int = 12288
    path: Path | None = None

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        enabled_raw = os.getenv("CORECODER_MEMORY_ENABLED", "1").strip().lower()
        enabled = enabled_raw not in ("0", "false", "no", "off")
        soft = _env_int("CORECODER_MEMORY_SOFT_BYTES", 8192)
        hard = _env_int("CORECODER_MEMORY_HARD_BYTES", 12288)
        if hard < soft:
            hard = soft
        return cls(
            enabled=enabled,
            interval_hours=_env_float("CORECODER_DREAM_INTERVAL_HOURS", 4.0),
            min_tokens=_env_int("CORECODER_DREAM_MIN_TOKENS", 2000),
            soft_bytes=soft,
            hard_bytes=hard,
            path=default_memory_path(),
        )


@dataclass
class MemoryEntry:
    id: str
    session: str
    seq: int
    date: str
    text: str
    line_index: int

    @property
    def source(self) -> str:
        return f"{self.session}#{self.seq}"

    def render(self) -> str:
        return f"- [{self.id}] (source: {self.source}, {self.date}) {self.text}"


@dataclass
class ApplyResult:
    applied: list[dict] = field(default_factory=list)
    rejected: list[tuple[dict, str]] = field(default_factory=list)


def parse_entries(lines: list[str]) -> list[MemoryEntry]:
    entries: list[MemoryEntry] = []
    for index, line in enumerate(lines):
        match = _ENTRY_RE.match(line)
        if not match:
            continue
        entries.append(MemoryEntry(
            id=match.group("id"),
            session=match.group("session"),
            seq=int(match.group("seq")),
            date=match.group("date"),
            text=match.group("text").strip(),
            line_index=index,
        ))
    return entries


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _render(lines: list[str]) -> str:
    return "\n".join(lines).rstrip("\n") + "\n"


class MemoryStore:
    def __init__(self, config: MemoryConfig | None = None):
        self.config = config or MemoryConfig.from_env()
        self.path = self.config.path or default_memory_path()
        self.dir = self.path.parent
        self.state_path = self.dir / "memory_state.json"
        self.journal_path = self.dir / "memory_journal.jsonl"
        self.lock_path = self.dir / "memory.lock"

    # -- reading ---------------------------------------------------------

    def load_text(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def load_lines(self) -> list[str]:
        return self.load_text().splitlines()

    def entries(self) -> list[MemoryEntry]:
        return parse_entries(self.load_lines())

    def exists(self) -> bool:
        return self.path.exists()

    # -- locking ---------------------------------------------------------

    @contextmanager
    def locked(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        if fcntl is None:
            yield
            return
        with open(self.lock_path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    # -- writing ---------------------------------------------------------

    def _write_atomic(self, text: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        staged = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self.dir, prefix=".memory-", suffix=".tmp", delete=False,
            ) as handle:
                staged = Path(handle.name)
                handle.write(text)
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

    def _journal(self, records: list[dict]) -> None:
        if not records:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.journal_path, "a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass  # audit trail loss must not break memory updates

    @staticmethod
    def _clean_text(value: object) -> str | None:
        if not isinstance(value, str):
            return None
        text = value.strip()
        if not text or "\n" in text or "\r" in text:
            return None
        if len(text) > _MAX_FACT_CHARS:
            return None
        return text

    @staticmethod
    def _clean_source(value: object) -> tuple[str, int] | None:
        if not isinstance(value, dict):
            return None
        session = value.get("session")
        seq = value.get("seq")
        if not isinstance(session, str) or not session.strip():
            return None
        if not isinstance(seq, int) or isinstance(seq, bool) or seq <= 0:
            return None
        return session.strip(), seq

    def apply_ops(
        self,
        ops: list,
        *,
        valid_sources: set[tuple[str, int]] | None = None,
        session_id: str = "",
        dry_run: bool = False,
    ) -> ApplyResult:
        """Validate and apply dream-proposed operations atomically."""
        result = ApplyResult()
        journal: list[dict] = []
        today = time.strftime("%Y-%m-%d")
        original = self.load_lines()
        working = list(original)
        if not any(line.startswith("# ") for line in working) and working == []:
            working = list(_DEFAULT_HEADER)

        for op in ops:
            outcome = self._apply_one(op, working, valid_sources, today, session_id, journal)
            if outcome[0] == "ok":
                result.applied.append(outcome[1])
            else:
                result.rejected.append((outcome[1], outcome[2]))

        if result.applied and not dry_run:
            self._write_atomic(_render(working))
        if not dry_run and journal:
            self._journal(journal)
        return result

    def _apply_one(
        self,
        op: object,
        working: list[str],
        valid_sources: set[tuple[str, int]] | None,
        today: str,
        session_id: str,
        journal: list[dict],
    ) -> tuple[str, dict, str]:
        if not isinstance(op, dict):
            return "reject", {"op": op}, "operation must be an object"
        kind = op.get("op")
        if kind not in _OPS:
            return "reject", op, f"unknown op {kind!r}"

        entries = parse_entries(working)
        by_id = {entry.id: entry for entry in entries}
        existing = {_normalize(entry.text): entry.id for entry in entries}

        def reject(reason: str):
            journal.append({
                "ts": time.time(), "session": session_id, "op": kind,
                "status": "rejected", "reason": reason, "raw": op,
            })
            return "reject", op, reason

        def accept(record: dict, lines: list[str]):
            working[:] = lines
            journal.append({
                "ts": time.time(), "session": session_id, "op": kind,
                "status": "applied", "id": record.get("id"),
                "text": record.get("text"), "source": record.get("source"),
            })
            return "ok", record

        hard = self.config.hard_bytes

        if kind == "add":
            text = self._clean_text(op.get("text"))
            if text is None:
                return reject(f"text must be one non-empty line of at most {_MAX_FACT_CHARS} chars")
            source = self._clean_source(op.get("source"))
            if source is None:
                return reject("add requires source {session, seq}")
            if valid_sources is not None and source not in valid_sources:
                return reject("source seq is not part of the processed batch")
            if _normalize(text) in existing:
                return reject("duplicate of an existing memory")
            digest = hashlib.sha1(f"{source[0]}#{source[1]}:{text}".encode("utf-8")).hexdigest()
            entry_id = f"m_{digest[:6]}"
            counter = 6
            while entry_id in by_id and counter < len(digest):
                counter += 1
                entry_id = f"m_{digest[:counter]}"
            if entry_id in by_id:
                return reject("could not allocate a unique id")
            line = MemoryEntry(entry_id, source[0], source[1], today, text, len(working)).render()
            candidate = working + [line]
            if len(_render(candidate).encode("utf-8")) > hard:
                return reject(f"memory file would exceed the hard limit of {hard} bytes")
            record = {"op": "add", "id": entry_id, "text": text,
                      "source": {"session": source[0], "seq": source[1]}}
            return accept(record, candidate)

        entry_id = op.get("id")
        if not isinstance(entry_id, str) or entry_id not in by_id:
            return reject(f"unknown memory id {entry_id!r}")
        entry = by_id[entry_id]

        if kind == "delete":
            candidate = [line for i, line in enumerate(working) if i != entry.line_index]
            record = {"op": "delete", "id": entry_id, "reason": op.get("reason", "")}
            return accept(record, candidate)

        # update
        text = self._clean_text(op.get("text"))
        if text is None:
            return reject(f"text must be one non-empty line of at most {_MAX_FACT_CHARS} chars")
        if _normalize(text) != _normalize(entry.text) and _normalize(text) in existing:
            return reject("update duplicates another existing memory")
        source = (entry.session, entry.seq)
        if op.get("source") is not None:
            cleaned = self._clean_source(op.get("source"))
            if cleaned is None:
                return reject("update source must be {session, seq}")
            if valid_sources is not None and cleaned not in valid_sources:
                return reject("source seq is not part of the processed batch")
            source = cleaned
        updated = MemoryEntry(entry.id, source[0], source[1], today, text, entry.line_index).render()
        candidate = list(working)
        candidate[entry.line_index] = updated
        if len(_render(candidate).encode("utf-8")) > hard:
            return reject(f"memory file would exceed the hard limit of {hard} bytes")
        record = {"op": "update", "id": entry_id, "text": text,
                  "source": {"session": source[0], "seq": source[1]}}
        return accept(record, candidate)
