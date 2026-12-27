"""Background memory consolidation ("dream").

Consumes the incremental transcript after each session's ``dream_seq`` cursor
(as compact digests, never the full transcript), asks the LLM for structured
memory operations, applies them deterministically through MemoryStore, and
only then advances that session's cursor in its log.

Triggering is lazy: the CLI calls ``maybe_dream`` after a completed turn. It
runs when at least ``interval_hours`` have passed since the last dream (or the
first check, which just starts the timer) and enough new content has
accumulated. A manual ``/dream`` forces a run and resets the timer.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .context import _approx_tokens
from .memory import MemoryConfig, MemoryStore
from .session_log import CHAT, EVENT, SessionLog, build_digest
from .session_memory import SessionMemoryStore

CHUNK_TOKEN_BUDGET = 30_000
MAX_CHUNKS_PER_RUN = 8
_MAX_DIGEST_LINE = 2000

_DREAM_SYSTEM_PROMPT = """\
You maintain the long-term memory file of a coding agent. The file is injected
in full into every future session, so it must stay small, dense and useful.

From the NEW TRANSCRIPT CHUNK below, propose memory operations:
- Record only durable, cross-session knowledge: user preferences and working
  style, project conventions, recurring pitfalls, explicit corrections/feedback.
- Never record secrets, credentials, one-off task details or transient state.
- Do not duplicate existing memories; merge near-duplicates with "update".
- Keep every existing memory unless the new evidence clearly contradicts it.
- Every add needs a source {{"session": "<id>", "seq": N}} taken from a record
  number (#N) inside the chunk. update may include a new source the same way.
- Prefer update/delete over growing the file: the hard size limit is {hard}
  bytes and the file is currently {current} bytes. Soft target: {soft} bytes.
- "text" must be a single line of at most 300 characters.

Reply with ONLY a JSON object, no prose and no code fences:
{{"ops": [
  {{"op": "add", "text": "...", "source": {{"session": "...", "seq": 12}}}},
  {{"op": "update", "id": "m_abc123", "text": "...", "source": {{"session": "...", "seq": 15}}}},
  {{"op": "delete", "id": "m_def456", "reason": "..."}}
]}}
If nothing is worth remembering, return {{"ops": []}}.

CURRENT MEMORY FILE:
{memory}
"""


@dataclass
class DreamReport:
    applied: list[dict] = field(default_factory=list)
    rejected: list[tuple[dict, str]] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)
    chunks: int = 0
    errors: list[str] = field(default_factory=list)
    dry_run: bool = False
    skipped: str | None = None

    @property
    def changed(self) -> bool:
        return bool(self.applied)


# -- dream timer state ---------------------------------------------------


def _read_last_dream(state_path: Path) -> float | None:
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("last_dream_at")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _write_last_dream(state_path: Path, when: float) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=state_path.parent, prefix=".dream-", suffix=".tmp", delete=False,
        ) as handle:
            staged = Path(handle.name)
            json.dump({"last_dream_at": when}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, state_path)
        staged = None
    finally:
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass


# -- pending deltas ------------------------------------------------------


def _digest_of(record: dict) -> str:
    digest = record.get("digest")
    if isinstance(digest, str) and digest.strip():
        return digest.strip()[:_MAX_DIGEST_LINE]
    return build_digest(record, record.get("seq"))[:_MAX_DIGEST_LINE]


def _delta_for_log(log: SessionLog) -> dict | None:
    memory_state = log.state().get("memory", {})
    cursor = memory_state.get("dream_seq")
    cursor = cursor if isinstance(cursor, int) and cursor >= 0 else 0
    all_records = log.records()
    turn_ends = [
        record for record in all_records
        if record.get("kind") == EVENT and record.get("event") == "turn_end"
    ]
    cutoff = log.last_seq
    if turn_ends:
        # only turns that finished cleanly may teach long-term memory; an
        # unclosed/interrupted/failed turn might contain half-finished reasoning
        completed = [
            record["seq"] for record in turn_ends
            if record.get("status") == "completed"
        ]
        if not completed:
            return None
        cutoff = max(completed)
    records = [
        record for record in all_records
        if record.get("kind") == CHAT
        and record.get("seq", 0) > cursor
        and record.get("seq", 0) <= cutoff
    ]
    if not records:
        return None
    tokens = sum(_approx_tokens(_digest_of(record)) for record in records)
    last_ts = records[-1].get("ts") if isinstance(records[-1].get("ts"), (int, float)) else 0.0
    return {
        "session_id": log.session_id,
        "log": log,
        "records": records,
        "start_seq": records[0]["seq"],
        "end_seq": records[-1]["seq"],
        "cutoff": cutoff,
        "tokens": tokens,
        "last_ts": last_ts,
    }


def collect_pending(current_log: SessionLog | None = None) -> list[dict]:
    """Pending chat deltas across all session logs, current session first."""
    from . import session

    directory = session.SESSIONS_DIR
    current_id = current_log.session_id if current_log is not None else None
    current_path = current_log.path.resolve() if current_log is not None and current_log.path is not None else None
    seen_paths: set[Path] = set()
    included_ids: set[str] = set()
    deltas: list[dict] = []
    if directory.exists():
        for path in sorted(directory.glob("*.jsonl")):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            # reuse the live log object for the current session so a state
            # record appended by dream is visible to the agent's next append
            if current_log is not None and resolved == current_path and path.stem == current_id:
                log = current_log
            else:
                log = SessionLog(path.stem, path=path)
            delta = _delta_for_log(log)
            if delta is not None:
                deltas.append(delta)
                included_ids.add(delta["session_id"])
    if current_log is not None and current_id not in included_ids and (
        current_log.path is None or current_log.path.resolve() not in seen_paths
    ):
        delta = _delta_for_log(current_log)
        if delta is not None:
            deltas.append(delta)
    deltas.sort(key=lambda d: (d["session_id"] == current_id, d["last_ts"]), reverse=True)
    return deltas


def _split_chunks(records: list[dict]) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    chunk: list[dict] = []
    tokens = 0
    for record in records:
        cost = _approx_tokens(_digest_of(record))
        if chunk and tokens + cost > CHUNK_TOKEN_BUDGET:
            chunks.append(chunk)
            chunk = []
            tokens = 0
        chunk.append(record)
        tokens += cost
    if chunk:
        chunks.append(chunk)
    return chunks


def _format_chunk(chunk: list[dict]) -> str:
    return "\n".join(
        f"#{record.get('seq')} {record.get('role')}: {_digest_of(record)}" for record in chunk
    )


def _parse_ops(content: object) -> list:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty reply")
    text = content.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object in reply") from None
        data = json.loads(text[start:end + 1])
    if not isinstance(data, dict) or not isinstance(data.get("ops"), list):
        raise ValueError("reply JSON must be an object with an 'ops' list")
    return data["ops"]


def _request_ops(
    llm, store: MemoryStore, session_id: str, chunk: list[dict],
    candidates: list[tuple[dict, int]] | None = None,
) -> list:
    memory_text = store.load_text() or "(empty)"
    system = _DREAM_SYSTEM_PROMPT.format(
        hard=store.config.hard_bytes,
        soft=store.config.soft_bytes,
        current=len(memory_text.encode("utf-8")),
        memory=memory_text,
    )
    user = (
        f"Session: {session_id}\n"
        f"New transcript chunk (#{chunk[0]['seq']} to #{chunk[-1]['seq']}), digest form:\n"
        + _format_chunk(chunk)
    )
    if candidates:
        lines = []
        for entry, effective_source in candidates:
            lines.append(
                f"- [{entry.id}] created=#{entry.created} "
                f"(source: #{effective_source}) {entry.text}"
            )
        user += (
            "\n\nSESSION MEMORY CANDIDATES (notes the agent explicitly kept during "
            "this session; promote only facts worth persisting across sessions, "
            "using the shown source seq in {\"session\": \"" + session_id + "\", "
            "\"seq\": N}):\n" + "\n".join(lines)
        )
    response = llm.chat(messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])
    return _parse_ops(getattr(response, "content", None))


# -- entry point ---------------------------------------------------------


def maybe_dream(
    agent,
    *,
    force: bool = False,
    dry_run: bool = False,
    now: float | None = None,
) -> DreamReport:
    """Run one dream pass. Never raises; failures leave cursors untouched."""
    report = DreamReport(dry_run=dry_run)
    try:
        config: MemoryConfig = getattr(agent, "memory_config", None) or MemoryConfig.from_env()
        if not config.enabled:
            report.skipped = "memory is disabled"
            return report
        llm = getattr(agent, "llm", None)
        if llm is None:
            report.skipped = "no model available"
            return report
        store = getattr(agent, "memory_store", None) or MemoryStore(config)
        now = time.time() if now is None else now

        last = _read_last_dream(store.state_path)
        if not force:
            if last is None:
                _write_last_dream(store.state_path, now)  # start the lazy timer
                report.skipped = "dream timer started"
                return report
            if now - last < config.interval_hours * 3600:
                report.skipped = "not due yet"
                return report

        current_log = getattr(agent, "session_log", None)
        deltas = collect_pending(current_log)
        if not deltas:
            report.skipped = "no new content"
            return report
        total_tokens = sum(d["tokens"] for d in deltas)
        if not force and total_tokens < config.min_tokens:
            report.skipped = "not enough new content"
            return report

        failed = False
        with store.locked():
            chunks_done = 0
            for delta in deltas:
                if chunks_done >= MAX_CHUNKS_PER_RUN or failed:
                    break
                report.sessions.append(delta["session_id"])
                candidates: list[tuple[dict, int]] = []
                try:
                    cutoff = delta.get("cutoff", delta["end_seq"])
                    for entry in SessionMemoryStore(delta["session_id"]).entries():
                        if entry.created > cutoff:
                            continue
                        effective_source = entry.source if entry.source is not None else entry.created
                        if effective_source > 0:
                            candidates.append((entry, effective_source))
                except OSError:
                    candidates = []
                for chunk in _split_chunks(delta["records"]):
                    if chunks_done >= MAX_CHUNKS_PER_RUN:
                        break
                    try:
                        ops = _request_ops(
                            llm, store, delta["session_id"], chunk, candidates=candidates,
                        )
                    except Exception as exc:  # noqa: BLE001
                        report.errors.append(f"{delta['session_id']}#{chunk[0]['seq']}: {exc}")
                        failed = True
                        break
                    valid_sources = {(delta["session_id"], record["seq"]) for record in chunk}
                    valid_sources.update(
                        (delta["session_id"], effective_source)
                        for _entry, effective_source in candidates
                    )
                    result = store.apply_ops(
                        ops,
                        valid_sources=valid_sources,
                        session_id=delta["session_id"],
                        dry_run=dry_run,
                    )
                    report.applied.extend(result.applied)
                    report.rejected.extend(result.rejected)
                    if not dry_run:
                        delta["log"].append_state(memory={"dream_seq": chunk[-1]["seq"]})
                    report.chunks += 1
                    chunks_done += 1
            if not dry_run and not failed:
                _write_last_dream(store.state_path, now)
            elif dry_run and not failed:
                pass  # dry run never moves the timer or cursors
    except Exception as exc:  # noqa: BLE001
        report.errors.append(str(exc))
    return report
