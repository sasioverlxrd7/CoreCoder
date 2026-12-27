"""Multi-layer context compression over an append-only session log.

The log (``session_log.SessionLog``) is authoritative and never rewritten.
The message list the model sees is a *view*:

    [summary preamble] + log records with seq > fold_seq

Three layers, each triggered by its own fraction of the *usable* window
(``max_tokens`` minus system prompt, tool schemas, memory and output reserve):

  Layer 1 (tool_snip)      - replace verbose tool results in the view with a
                             head/tail stub that points back into the log
                             via ``ref=#seq`` (never touches the log)
  Layer 2 (summarize)      - fold the oldest messages into a rolling summary,
                             incrementally: only records between the old and
                             new fold_seq are summarized, and the previous
                             summary is carried forward verbatim
  Layer 3 (hard_collapse)  - emergency fold keeping only the last few messages
                             (same fold watermark; never re-summarizes a summary)

L2 and L3 share one ``fold_seq`` watermark and each fold is persisted as a
``state`` record in the log, so a resumed session rebuilds the exact view.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLM
    from .session_log import SessionLog

_CJK_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿　-〿＀-･]")
_SYMBOL_RE = re.compile(r"[^\w\s]")

_KEEP_RECENT_MIN = 8
_FOLD_TARGET_FRACTION = 0.6
_COLLAPSE_TARGET_FRACTION = 0.5
_FLATTEN_MSG_CHARS = 1000
_FLATTEN_TOTAL_CHARS = 20_000


def _approx_tokens(text: str) -> int:
    """Rough token count: CJK ~1.5 chars/token, symbol-dense code ~2.8,
    other prose ~3.4. Flat 3-chars counting reads a Chinese-heavy session at
    half its real size, so compression would trigger too late; round up."""
    cjk = len(_CJK_RE.findall(text))
    rest = len(text) - cjk
    dense = rest > 0 and len(_SYMBOL_RE.findall(text)) / len(text) > 0.25
    return math.ceil(cjk / 1.5) + int(rest / (2.8 if dense else 3.4))


def estimate_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        if isinstance(content := m.get("content"), str) and content:
            total += _approx_tokens(content)
        if m.get("tool_calls"):
            total += _approx_tokens(str(m["tool_calls"]))
    return total


def context_usage(messages: list[dict]) -> dict:
    """Break down the message buffer using the compactor's token estimate."""
    counts = dict.fromkeys(("dialogue", "summary", "tool_calls", "tool_results", "other"), 0)
    by_role = {"user": "dialogue", "assistant": "dialogue", "tool": "tool_results"}
    summary_end = 2 if ContextManager.has_summary_prefix(messages) else 0
    unestimated = 0
    for index, message in enumerate(messages):
        content = message.get("content")
        if isinstance(content, str):
            component = "summary" if index < summary_end else by_role.get(message.get("role"), "other")
            counts[component] += _approx_tokens(content)
        elif content is not None:
            unestimated += 1
        if calls := message.get("tool_calls"):
            counts["tool_calls"] += _approx_tokens(str(calls))
    return {"estimated_tokens": sum(counts.values()), "by_component": counts,
            "unestimated_content_messages": unestimated}


class ContextManager:
    def __init__(self, max_tokens: int = 128_000, log: "SessionLog | None" = None):
        self.max_tokens = max_tokens
        self.log = log
        self.overhead_tokens = 0
        self.usable_tokens = max_tokens
        self.fold_seq = 0
        self.summary = ""
        self.summary_marker = "compress"  # "compress" | "collapse"
        self._recalc()

    # -- thresholds ------------------------------------------------------

    def _recalc(self) -> None:
        usable = self.max_tokens - self.overhead_tokens
        if self.overhead_tokens > 0:
            # never collapse the window to nothing on tiny configurations
            usable = max(usable, min(8000, self.max_tokens))
        self.usable_tokens = max(1, usable)
        # layer thresholds are fractions of the *usable* window
        self._snip_at = int(self.usable_tokens * 0.50)       # 50% -> snip tool outputs
        self._summarize_at = int(self.usable_tokens * 0.70)  # 70% -> LLM fold
        self._collapse_at = int(self.usable_tokens * 0.90)   # 90% -> hard fold

    def set_overhead(self, tokens: int) -> None:
        """Record fixed window costs: system prompt, tool schemas, memory, output."""
        self.overhead_tokens = max(0, int(tokens))
        self._recalc()

    @property
    def compaction_thresholds(self) -> tuple[int, int, int]:
        return self._snip_at, self._summarize_at, self._collapse_at

    # -- log-backed state ------------------------------------------------

    def restore(self) -> None:
        """Load fold state from the log's latest state snapshot."""
        if self.log is None:
            return
        context = self.log.state().get("context", {})
        fold_seq = context.get("fold_seq")
        if isinstance(fold_seq, int) and fold_seq >= 0:
            self.fold_seq = fold_seq
        if isinstance(context.get("summary"), str):
            self.summary = context["summary"]
        if context.get("marker") in ("compress", "collapse"):
            self.summary_marker = context["marker"]

    def _persist_context(self) -> None:
        if self.log is None:
            return
        self.log.append_state(context={
            "fold_seq": self.fold_seq,
            "summary": self.summary,
            "marker": self.summary_marker,
        })

    def reset(self) -> None:
        self.fold_seq = 0
        self.summary = ""
        self.summary_marker = "compress"

    _SUMMARY_MARKER = "[Context compressed - conversation summary]"
    _COLLAPSE_MARKER = "[Hard context reset]"
    _SUMMARY_ACK = "Got it, I have the context from our earlier conversation."
    _COLLAPSE_ACK = "Context restored. Continuing from where we left off."

    def _marker(self) -> str:
        return self._COLLAPSE_MARKER if self.summary_marker == "collapse" else self._SUMMARY_MARKER

    def _ack(self) -> str:
        return self._COLLAPSE_ACK if self.summary_marker == "collapse" else self._SUMMARY_ACK

    def rebuild_view(self) -> list[dict]:
        """Derive the working message view from the log and fold state."""
        from .session_log import record_to_message

        messages: list[dict] = []
        if self.summary:
            messages.append({"role": "user", "content": f"{self._marker()}\n{self.summary}"})
            messages.append({"role": "assistant", "content": self._ack()})
        if self.log is not None:
            for record in self.log.records_since(self.fold_seq):
                messages.append(record_to_message(record))
        return self.order_tool_replies(messages)

    @staticmethod
    def order_tool_replies(messages: list[dict]) -> list[dict]:
        """Put each tool batch back into assistant tool_calls order.

        Parallel tool results are appended to the log as they finish; the
        provider expects the replies to match the declared call order.
        """
        ordered: list[dict] = []
        index = 0
        while index < len(messages):
            message = messages[index]
            ordered.append(message)
            index += 1
            calls = message.get("tool_calls") if message.get("role") == "assistant" else None
            if not isinstance(calls, list) or not calls:
                continue
            batch: list[dict] = []
            while index < len(messages) and messages[index].get("role") == "tool":
                batch.append(messages[index])
                index += 1
            by_id = {
                m.get("tool_call_id"): m for m in batch
                if isinstance(m.get("tool_call_id"), str)
            }
            ids = [call.get("id") for call in calls if isinstance(call, dict)]
            unique = isinstance(ids, list) and all(isinstance(i, str) for i in ids) and len(set(ids)) == len(ids)
            if unique and len(batch) == len(ids) and all(i in by_id for i in ids):
                ordered.extend(by_id[i] for i in ids)
            else:
                # ambiguous batch (duplicate or missing call ids): keep log order
                ordered.extend(batch)
        return ordered

    @classmethod
    def has_summary_prefix(cls, messages: list[dict]) -> bool:
        if len(messages) < 2 or messages[0].get("role") != "user":
            return False
        content = messages[0].get("content")
        if not isinstance(content, str):
            return False
        return any(
            content.startswith(marker + "\n") and messages[1] == {"role": "assistant", "content": ack}
            for marker, ack in ((cls._SUMMARY_MARKER, cls._SUMMARY_ACK), (cls._COLLAPSE_MARKER, cls._COLLAPSE_ACK))
        )

    @classmethod
    def _split_prior_summary(cls, messages: list[dict]) -> tuple[str, list[dict]]:
        """Separate a summary this manager wrote from the turns after it."""
        if len(messages) >= 2 and messages[0].get("role") == "user":
            head = messages[0].get("content") if isinstance(messages[0].get("content"), str) else ""
            for marker in (cls._SUMMARY_MARKER, cls._COLLAPSE_MARKER):
                if head.startswith(marker):
                    prior = head[len(marker):].lstrip("\n")
                    rest = messages[1:]
                    if rest and rest[0].get("role") == "assistant":
                        rest = rest[1:]
                    return prior, rest
        return "", messages

    # -- compression -----------------------------------------------------

    def maybe_compress(self, messages: list[dict], llm: "LLM | None" = None, *, force: bool = False) -> bool:
        """Apply compression layers as needed. Returns True if anything changed."""
        current = estimate_tokens(messages)
        compressed = False

        # Layer 1: snip verbose tool outputs in the view (never touches the log)
        if (force or current > self._snip_at) and self._snip_tool_outputs(messages):
            compressed = True
            current = estimate_tokens(messages)

        # Layer 2: incremental fold of old messages into the rolling summary
        if (current > self._summarize_at or force) and self._foldable(messages):
            if self._fold(
                messages, llm,
                keep_recent=_KEEP_RECENT_MIN,
                marker="compress",
                target=int(self.usable_tokens * _FOLD_TARGET_FRACTION),
            ):
                compressed = True
                current = estimate_tokens(messages)

        # Layer 3: emergency fold keeping only the last few messages
        if current > self._collapse_at and self._foldable(messages, keep_recent=2):
            if self._fold(
                messages, llm,
                keep_recent=2,
                marker="collapse",
                target=int(self.usable_tokens * _COLLAPSE_TARGET_FRACTION),
            ):
                compressed = True
                current = estimate_tokens(messages)

        # Last resort: a single oversized message still over the hard limit
        if current > max(self._collapse_at, int(self.usable_tokens * 0.95)) and self._truncate_oversized(messages):
            compressed = True

        return compressed

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        """Layer 1: replace verbose tool results in the view with a head/tail
        stub pointing at the authoritative record via ``ref=#seq``."""
        changed = False
        for m in messages:
            if m.get("role") != "tool" or m.get("_snipped") or m.get("_no_snip"):
                continue
            content = m.get("content")
            if not isinstance(content, str) or len(content) <= 1500:
                continue
            lines = content.splitlines()
            if len(lines) <= 6:
                continue
            seq = m.get("_seq")
            if isinstance(seq, int):
                hint = (
                    f"\n... [{len(lines)} lines, {len(content)} chars snipped; ref=#{seq} — "
                    f"call read_history(seq={seq}, lines=...) for the full content] ...\n"
                )
            else:
                hint = f"\n... ({len(lines)} lines, snipped to save context) ...\n"
            m["content"] = "\n".join(lines[:3]) + hint + "\n".join(lines[-3:])
            m["_snipped"] = True
            changed = True
        return changed

    @staticmethod
    def _truncate_oversized(messages: list[dict]) -> bool:
        """Emergency view-only truncation of a single huge non-summary message."""
        changed = False
        summary_end = 2 if ContextManager.has_summary_prefix(messages) else 0
        for m in messages[summary_end:]:
            if m.get("_snipped") or m.get("_no_snip"):
                continue
            content = m.get("content")
            if not isinstance(content, str) or len(content) <= 8000:
                continue
            seq = m.get("_seq")
            ref = f"ref=#{seq} — call read_history(seq={seq})" if isinstance(seq, int) else "content omitted"
            head, tail = content[:3000], content[-2000:]
            m["content"] = f"{head}\n... [{len(content)} chars truncated; {ref}] ...\n{tail}"
            m["_snipped"] = True
            changed = True
        return changed

    @staticmethod
    def _safe_split(messages: list[dict], keep_recent: int) -> int:
        """Index where the kept tail should start.

        Walk the boundary back so a 'tool' result is never separated from the
        assistant message whose tool_calls produced it - an orphaned tool
        message has no preceding tool_calls and OpenAI-compatible APIs reject it.
        """
        split = max(0, len(messages) - keep_recent)
        while split > 0 and messages[split].get("role") == "tool":
            split -= 1
        return split

    @staticmethod
    def _advance_split(messages: list[dict], split: int, upper: int) -> int:
        """Move the fold boundary forward one unit without splitting a tool batch."""
        if split >= upper:
            return split
        prev = messages[split - 1] if split > 0 else None
        nxt = split + 1
        if isinstance(prev, dict) and prev.get("role") == "assistant" and prev.get("tool_calls"):
            while nxt < upper and messages[nxt].get("role") == "tool":
                nxt += 1
        while nxt < upper and messages[nxt].get("role") == "tool":
            nxt += 1
        return min(nxt, upper)

    @classmethod
    def _last_turn_start(cls, messages: list[dict], body_start: int) -> int:
        """Index of the last user turn (kept intact during every fold)."""
        for index in range(len(messages) - 1, body_start - 1, -1):
            if messages[index].get("role") == "user":
                return index
        return body_start

    def _foldable(self, messages: list[dict], keep_recent: int = _KEEP_RECENT_MIN) -> bool:
        body_start = 2 if self.has_summary_prefix(messages) else 0
        last_turn = self._last_turn_start(messages, body_start)
        split = min(self._safe_split(messages, keep_recent), last_turn)
        split = max(split, body_start)
        return split > body_start

    def _fold(self, messages: list[dict], llm: "LLM | None", *, keep_recent: int,
              marker: str, target: int) -> bool:
        """Fold the oldest messages into the rolling summary and advance fold_seq.

        Only messages after the previous fold are summarized; the previous
        summary is carried forward. On LLM failure nothing changes and the
        cursor does not advance, so the next trigger retries.
        """
        body_start = 2 if self.has_summary_prefix(messages) else 0
        last_turn = self._last_turn_start(messages, body_start)
        split = max(body_start, min(self._safe_split(messages, keep_recent), last_turn))

        # shrink the tail until it fits the target budget (hysteresis)
        while split < last_turn and estimate_tokens(messages[split:]) > target:
            advanced = self._advance_split(messages, split, last_turn)
            if advanced <= split:
                break
            split = advanced

        if split <= body_start:
            return False
        old = messages[body_start:split]
        if not old:
            return False

        seqs = [m["_seq"] for m in old if isinstance(m.get("_seq"), int)]
        if self.log is not None and not seqs:
            return False  # cannot map the fold to log positions

        prior = self.summary
        if not prior:
            # keep compatibility with a view whose summary we didn't track
            prior = self._split_prior_summary(messages)[0]

        new_summary = self._summarize_fold(prior, old, llm)
        if new_summary is None:
            return False
        if not new_summary.strip():
            new_summary = prior

        tail = messages[split:]
        self.summary = new_summary
        if seqs:
            self.fold_seq = max(self.fold_seq, max(seqs))
        if marker == "collapse" or self.summary_marker == "collapse":
            self.summary_marker = "collapse"
        else:
            self.summary_marker = "compress"
        self._persist_context()

        messages.clear()
        messages.append({"role": "user", "content": f"{self._marker()}\n{self.summary}"})
        messages.append({"role": "assistant", "content": self._ack()})
        messages.extend(tail)
        return True

    _FOLD_SYSTEM_PROMPT = (
        "You maintain the rolling summary of a coding-agent conversation. "
        "The transcript is stored separately and can be queried through "
        "read_history(seq=N), so the summary is a navigation index plus current "
        "task state rather than a verbatim record.\n"
        "Rules:\n"
        "- Carry every existing fact from the PREVIOUS SUMMARY forward verbatim "
        "unless the new messages explicitly contradict it.\n"
        "- Summarize ONLY the new messages provided; output the complete merged summary.\n"
        "- Preserve: file paths edited, key decisions, errors encountered, open "
        "questions, current task state.\n"
        "- Cite important evidence with its record number, e.g. #42.\n"
        "- Drop verbose command output, code listings, redundant back-and-forth.\n"
        "- Use short sections: Current task / Decisions / Files touched / Open issues."
    )

    def _flatten_records(self, messages: list[dict]) -> str:
        parts: list[str] = []
        total = 0
        omitted = 0
        for m in messages:
            role = m.get("role", "?")
            seq = m.get("_seq")
            ref = f"#{seq} " if isinstance(seq, int) else ""
            content = m.get("content")
            text = content if isinstance(content, str) else ""
            if role == "tool":
                text = text[:400]
            else:
                text = text[:_FLATTEN_MSG_CHARS]
            calls = m.get("tool_calls")
            if calls:
                names = []
                for call in calls:
                    if isinstance(call, dict):
                        name = (call.get("function") or {}).get("name")
                        if name:
                            names.append(name)
                if names:
                    text = (text + f" [called tools: {', '.join(names)}]").strip()
            line = f"[{ref}{role}] {text}"
            if total + len(line) > _FLATTEN_TOTAL_CHARS:
                omitted += 1
                continue
            parts.append(line)
            total += len(line)
        if omitted:
            parts.append(f"... ({omitted} earlier messages omitted; read them via read_history) ...")
        return "\n".join(parts)

    def _summarize_fold(self, prior: str, old: list[dict], llm: "LLM | None") -> str | None:
        flat = self._flatten_records(old)
        if llm is None:
            extracted = self._extract_key_info(old)
            return f"{prior}\n{extracted}".strip() if prior else extracted
        try:
            resp = llm.chat(messages=[
                {"role": "system", "content": self._FOLD_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"PREVIOUS SUMMARY:\n{prior or '(none)'}\n\n"
                        f"NEW MESSAGES TO MERGE:\n{flat}"
                    ),
                },
            ])
        except Exception:  # noqa: BLE001
            return None  # best-effort: keep the old summary, retry next trigger
        content = getattr(resp, "content", None)
        if not isinstance(content, str) or not content.strip():
            return None
        return content.strip()

    @staticmethod
    def _flatten(messages: list[dict]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "?")
            if isinstance(text := m.get("content"), str) and text:
                parts.append(f"[{role}] {text[:400]}")
        return "\n".join(parts)

    @staticmethod
    def _extract_key_info(messages: list[dict]) -> str:
        """Fallback: extract file paths, errors, and decisions without LLM."""
        import re
        files_seen = set()
        errors = []

        for m in messages:
            if not isinstance(text := m.get("content"), str) or not text:
                continue
            for match in re.finditer(r'[\w./\-]+\.\w{1,5}', text):
                files_seen.add(match.group())
            for line in text.splitlines():
                if "error" in line.lower():
                    errors.append(line.strip()[:150])

        parts = []
        if files_seen:
            parts.append(f"Files touched: {', '.join(sorted(files_seen)[:20])}")
        if errors:
            parts.append(f"Errors seen: {'; '.join(errors[:5])}")
        return "\n".join(parts) or "(no extractable context)"
