"""Core agent loop.

This is the heart of QuillCoder.  The pattern is simple:

    user message -> LLM (with tools) -> tool calls? -> execute -> loop
                                      -> text reply? -> return to user

It keeps looping until the LLM responds with plain text (no tool calls),
which means it's done working and ready to report back.

Every turn is also recorded as a small protocol in the append-only session
log: a ``turn`` (one user request/answer), its ``step``s (one model call plus
the tools it triggered) and control ``event`` records (step_start, tool_start,
step_end, turn_end). If the process dies, the unclosed tail lets
``resume_turn()`` classify each side effect from the log instead of blindly
re-running it.
"""

import concurrent.futures
import hashlib
import inspect
import json
import time

from . import checkpoints
from .context import ContextManager, estimate_tokens
from .llm import LLM, ToolCall
from .memory import MemoryConfig, MemoryStore
from .permissions import Permission
from .prompt import PLAN_MODE_PROMPT, system_prompt
from .replay import inspect_open_turn
from .sandbox import bind_broker, reset_broker
from .session_log import (
    CHAT,
    EVENT,
    INTERNAL,
    MARK,
    SUBAGENT,
    SessionLog,
    record_to_message,
    strip_private,
)
from .session_memory import SessionMemoryStore
from .tools import ALL_TOOLS
from .tools.agent import AgentTool
from .tools.base import Tool
from .tools.effects import args_digest, classify_effect, compute_effect
from .tools.history import ReadHistoryTool
from .tools.session_memory import SessionMemoryTool
from .tools.todo import TodoWriteTool

UNKNOWN_TOOL_RESULT = (
    "interrupted after this call started before its result was recorded; "
    "may or may not have completed; verify current state with read-only checks "
    "before retrying"
)
_LENGTH_ERROR = (
    "Error: the reply hit the max_tokens limit while writing this {name} call, "
    "so it was not executed. Retry with smaller arguments, or split the work "
    "into several calls."
)
_ERROR_PREFIXES = (
    "Error",
    "Permission denied",
    "Plan mode is on",
    "⚠ Blocked",
    "Sub-agent error",
    "Sub-agent skipped",
    "interrupted after",
)


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        max_context_tokens: int = 128_000,
        max_rounds: int = 50,
        permission=None,
        hooks=None,
        project_instructions: str | None = None,
        sandbox=None,
        session_log: SessionLog | None = None,
        shared_log: bool = False,
        memory_config: MemoryConfig | None = None,
    ):
        self.llm = llm
        self.tools = tools if tools is not None else ALL_TOOLS
        self.permission = permission
        self.hooks = hooks
        self.sandbox = sandbox
        self._tool_by_name = {t.name: t for t in self.tools}
        self.max_context_tokens = max_context_tokens
        self.max_rounds = max_rounds
        # long-term memory is snapshotted at the start of each chat() turn;
        # changes made by dream apply from the next turn on
        self.memory_config = memory_config or MemoryConfig.from_env()
        self.memory_store = MemoryStore(self.memory_config) if self.memory_config.enabled else None
        self._project_instructions = project_instructions
        self._memory_text = self.memory_store.load_text() if self.memory_store is not None else ""
        self.session_log = session_log if session_log is not None else SessionLog.ephemeral()
        self._shared_log = shared_log  # sub-agents share the log but never own fold state
        self.context = ContextManager(max_tokens=max_context_tokens)
        self.messages: list[dict] = []
        self.plan_mode = False  # toggled by /plan; while on, mutating tools are refused
        self.plan: dict | None = None  # {status: draft|approved, text}
        # finish_reason of the model reply that ended the last chat() turn
        # ("length" means the answer was cut off at max_tokens)
        self.last_finish_reason: str | None = None
        self._turn = 0
        self._step = 0
        self._turn_closed = True
        self._step_has_start = False
        self._step_end_written = True
        self._assistant_seq: int | None = None

        # wire up tool capabilities before the log is bound so runtime state
        # (todo list) has a tool instance to restore into
        self._todo = next((t for t in self.tools if isinstance(t, TodoWriteTool)), None)
        for t in self.tools:
            if isinstance(t, AgentTool):
                t._parent_agent = self
            if isinstance(t, ReadHistoryTool):
                t._agent = self
            if isinstance(t, SessionMemoryTool):
                t._agent = self

        self.session_memory_store: SessionMemoryStore | None = None
        self._session_memory_text = ""
        if not shared_log:
            self._bind_log(self.session_log)
        self._build_system()
        self.context.set_overhead(self._overhead_tokens())

    # -- log / memory wiring ---------------------------------------------

    def _bind_log(self, log: SessionLog, *, reset_runtime: bool = False) -> None:
        """Attach a log and rebuild messages + fold/runtime state from it."""
        self.session_log = log
        self.context.log = log
        self.context.reset()
        self.context.restore()
        # A log with an unclosed turn must stay untouched until resume_turn()
        # classifies its tail; legacy logs without turn bookkeeping still get
        # dangling tool calls repaired so the view stays API-valid.
        if inspect_open_turn(log) is None:
            log.backfill_pending()
        self.context.restore()
        self.messages = self.context.rebuild_view()
        if reset_runtime and not self._shared_log:
            # switching branches must not leak the old branch's guard rails
            self.plan_mode = False
            self.plan = None
            if self._todo is not None:
                self._todo._tasks = []
            from .tools.bash import set_tracked_cwd

            set_tracked_cwd(None)
        self._apply_runtime_state()
        if not self._shared_log:
            self.session_memory_store = SessionMemoryStore(
                log.session_id, persistent=log.path is not None,
            )
            self._session_memory_text = self.session_memory_store.load_text()
        self._turn_closed = True
        self._turn = 0
        self._step = 0

    def attach_session(self, session_id: str) -> None:
        """Switch to the persistent log for session_id (resume or fresh session)."""
        self._bind_log(SessionLog(session_id), reset_runtime=True)
        self._build_system()
        self.context.set_overhead(self._overhead_tokens())

    def _apply_runtime_state(self) -> None:
        runtime = self.session_log.state().get("runtime", {})
        if self._shared_log or not isinstance(runtime, dict):
            return
        if isinstance(runtime.get("plan_mode"), bool):
            self.plan_mode = runtime["plan_mode"]
        if "plan" in runtime:
            plan = runtime.get("plan")
            if isinstance(plan, dict) and plan.get("status") in ("draft", "approved") and isinstance(plan.get("text"), str):
                self.plan = {"status": plan["status"], "text": plan["text"]}
            else:
                self.plan = None
        todo = runtime.get("todo")
        if isinstance(todo, list) and self._todo is not None:
            cleaned = []
            for item in todo:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("content"), str)
                    and item.get("status") in ("pending", "in_progress", "done")
                ):
                    cleaned.append({"content": item["content"], "status": item["status"]})
            self._todo._tasks = cleaned
        cwd = runtime.get("cwd")
        if isinstance(cwd, str) and cwd:
            from .tools.bash import set_tracked_cwd

            set_tracked_cwd(cwd)

    def persist_runtime(self) -> None:
        """Snapshot todo / cwd / plan_mode / plan into the log's state."""
        if self._shared_log:
            return
        from .tools.bash import get_tracked_cwd

        runtime = {
            "todo": list(self._todo._tasks) if self._todo is not None else [],
            "cwd": get_tracked_cwd(),
            "plan_mode": bool(self.plan_mode),
            "plan": self.plan,
        }
        self.session_log.append_state(runtime=runtime)

    def _build_system(self) -> None:
        self._system = system_prompt(
            self.tools,
            project_instructions=self._project_instructions,
            long_term_memory=self._memory_text,
            session_memory=self._session_memory_text,
        )

    def _refresh_memory(self) -> None:
        """Re-read memory.md at turn start; rebuild only when it changed."""
        if self.memory_store is None:
            return
        text = self.memory_store.load_text()
        if text != self._memory_text:
            self._memory_text = text
            self._build_system()
            self.context.set_overhead(self._overhead_tokens())

    def _refresh_session_memory(self) -> None:
        if self.session_memory_store is None:
            return
        text = self.session_memory_store.load_text()
        if text != self._session_memory_text:
            self._session_memory_text = text
            self._build_system()
            self.context.set_overhead(self._overhead_tokens())

    def session_memory_anchor(self) -> int:
        if isinstance(self._assistant_seq, int):
            return self._assistant_seq
        return self.session_log.last_seq

    def _overhead_tokens(self) -> int:
        system = self._system
        if self.plan_mode:
            system += "\n\n" + PLAN_MODE_PROMPT
        schemas = json.dumps(self._tool_schemas(), ensure_ascii=False)
        extra = getattr(self.llm, "extra", None)
        output = extra.get("max_tokens") if isinstance(extra, dict) else None
        output = output if isinstance(output, int) and output > 0 else 4096
        return (
            estimate_tokens([{"role": "system", "content": system}])
            + estimate_tokens([{"role": "system", "content": schemas}])
            + output
        )

    # -- log writing helpers ---------------------------------------------

    def _record(self, record: dict, *, turn: int | None = None, step: int | None = None) -> int:
        """Append a record to the session log and mirror view kinds into messages."""
        record = dict(record)
        kind = record.get("kind", CHAT)
        if self._shared_log and kind != "state":
            record["kind"] = SUBAGENT
            kind = SUBAGENT
        if kind in (CHAT, INTERNAL, SUBAGENT):
            if turn is not None:
                record["turn"] = turn
            elif not isinstance(record.get("turn"), int):
                record["turn"] = self._turn
            if step is not None:
                record["step"] = step
            elif not isinstance(record.get("step"), int):
                record["step"] = self._step
        seq = self.session_log.append(record)
        stored = self.session_log.get(seq)
        if stored is None:
            stored = {"seq": seq, **record}
        if stored.get("kind") in (CHAT, INTERNAL, SUBAGENT):
            self.messages.append(record_to_message(stored))
        return seq

    def _record_message(
        self, message: dict, *, kind: str = CHAT, tool_name: str | None = None,
        meta: dict | None = None, turn: int | None = None, step: int | None = None,
    ) -> int:
        record: dict = {"kind": kind, "role": message.get("role"), "content": message.get("content")}
        if message.get("tool_calls"):
            record["tool_calls"] = message["tool_calls"]
        if message.get("tool_call_id"):
            record["tool_call_id"] = message["tool_call_id"]
        if message.get("reasoning_content") is not None:
            record["reasoning_content"] = message["reasoning_content"]
        if tool_name:
            record["tool_name"] = tool_name
        if meta:
            record.update(meta)
        return self._record(record, turn=turn, step=step)

    def _event(self, name: str, *, turn: int | None = None, step: int | None = None, **fields) -> int:
        record = {
            "kind": EVENT,
            "event": name,
            "turn": self._turn if turn is None else turn,
            "step": self._step if step is None else step,
        }
        record.update(fields)
        if self._shared_log:
            record["kind"] = SUBAGENT
        return self.session_log.append(record)

    def _mark(self, name: str, note: str = "", *, turn: int | None = None, step: int | None = None) -> int:
        if self._shared_log:
            return 0
        record = {
            "kind": MARK,
            "name": name,
            "note": note,
            "turn": self._turn if turn is None else turn,
            "step": self._step if step is None else step,
        }
        return self.session_log.append(record)

    def add_mark(self, name: str, note: str = "") -> int:
        """Add a named bookmark at the current tail of the log."""
        step = 0 if self._turn_closed else self._step
        return self._mark(name, note, turn=self._turn or 0, step=step)

    def _emit_step_start(self, turn: int, step: int) -> int:
        self._step_has_start = True
        canonical = json.dumps(
            self._full_messages(), sort_keys=True, ensure_ascii=False, default=str,
        )
        context_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self._event(
            "step_start", turn=turn, step=step,
            model=getattr(self.llm, "model", None),
            fold_seq=self.context.fold_seq,
            context_hash=context_hash,
        )

    def _emit_step_end(self, turn: int, step: int, status: str) -> int:
        self._step_end_written = True
        return self._event("step_end", turn=turn, step=step, status=status)

    def _emit_turn_end(self, turn: int, step: int, status: str) -> int:
        self._turn_closed = True
        return self._event("turn_end", turn=turn, step=step, status=status)

    def _rebuild_messages(self) -> None:
        if self.context.log is None:
            return
        self.context.restore()
        self.messages = self.context.rebuild_view()

    # -- tool bookkeeping -------------------------------------------------

    def _tool_result_record(self, tc) -> dict:
        """Build the log record for one finished tool call."""
        name = getattr(tc, "name", None)
        kind = INTERNAL if name == "read_history" else CHAT
        record: dict = {"kind": kind, "role": "tool", "tool_call_id": getattr(tc, "id", None)}
        if name:
            record["tool_name"] = name
        return record

    @staticmethod
    def _result_status(result: str) -> str:
        if result == "[interrupted]":
            return "interrupted"
        if isinstance(result, str) and result.startswith(_ERROR_PREFIXES):
            return "error"
        return "ok"

    def _record_tool_result(
        self, tc, result: str, *, status: str | None = None, duration_ms: int = 0,
        turn: int | None = None, step: int | None = None,
    ) -> int:
        record = self._tool_result_record(tc)
        record["content"] = result
        record["duration_ms"] = int(duration_ms)
        record["status"] = status or self._result_status(result)
        return self._record(
            record,
            turn=self._turn if turn is None else turn,
            step=self._step if step is None else step,
        )

    def _full_messages(self) -> list[dict]:
        system = self._system
        # re-injected every round, like the task list below, so a toggle made
        # between turns takes effect on the very next request
        if self.plan_mode:
            system += "\n\n" + PLAN_MODE_PROMPT
        # the task list is re-injected every round, so the model always sees the
        # current state rather than a stale copy buried in old tool results
        if self._todo is not None:
            rendered = self._todo.render()
            if rendered:
                system += "\n\n# Current task list\n" + rendered
        return [{"role": "system", "content": system}] + strip_private(self.messages)

    def _tool_schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools]

    # -- chat / resume ----------------------------------------------------

    def chat(self, user_input: str, on_token=None, on_tool=None, on_reasoning=None) -> str:
        """Process one user message. May involve multiple LLM/tool rounds."""
        self._refresh_memory()
        self._refresh_session_memory()
        if not self._shared_log:
            self._abandon_open_turn()
            turn = self.session_log.next_turn()
        else:
            turn = self._turn + 1
        self._turn = turn
        self._step = 0
        self.last_finish_reason = None
        if not self._shared_log:
            mark_name = f"turn-{turn}"
            if not any(m.get("name") == mark_name for m in self.session_log.marks()):
                self._mark(mark_name, user_input[:120], turn=turn, step=0)
        self._record({"role": "user", "content": user_input}, turn=turn, step=0)
        return self._drive_turn(
            turn, start_step=1, steps_used=0,
            on_token=on_token, on_tool=on_tool, on_reasoning=on_reasoning,
        )

    def _abandon_open_turn(self) -> None:
        """Close a crashed turn as interrupted before starting a fresh turn."""
        info = inspect_open_turn(self.session_log)
        if info is None:
            return
        turn = info["turn"]
        step = info.get("step") or 1
        results = info.get("tool_results") or {}
        for call_id, name in info.get("all_calls") or []:
            if call_id in results:
                continue
            record = {
                "kind": INTERNAL if name == "read_history" else CHAT,
                "role": "tool",
                "tool_call_id": call_id,
                "content": "[interrupted]",
                "duration_ms": 0,
                "status": "interrupted",
            }
            if name:
                record["tool_name"] = name
            self._record(record, turn=turn, step=step)
        final_close = info.get("phase") == "final_pending_close"
        close_status = "completed" if final_close else "interrupted"
        if step in info.get("step_starts", {}) and step not in info.get("step_ends", {}):
            self._emit_step_end(turn, step, close_status)
        self._emit_turn_end(turn, step, close_status)
        self._rebuild_messages()
        if not self._shared_log:
            self.persist_runtime()

    def pending_resume_info(self) -> dict:
        """Describe an unclosed turn without touching it."""
        from .replay import resume_status

        return resume_status(self.session_log)

    def _drive_turn(
        self, turn: int, *, start_step: int, steps_used: int,
        step_started: bool = False, on_token=None, on_tool=None, on_reasoning=None,
    ) -> str:
        self._turn = turn
        self._turn_closed = False
        status = "failed"
        self._step = max(start_step - 1, 0)
        try:
            remaining = max(0, self.max_rounds - steps_used)
            for _ in range(remaining):
                self._step += 1
                step = self._step
                self._step_end_written = False
                self._step_has_start = False
                self._assistant_seq = None
                self.context.maybe_compress(self.messages, self.llm)
                if not step_started:
                    self._emit_step_start(turn, step)
                else:
                    self._step_has_start = True
                    step_started = False

                started = time.monotonic()
                resp = self.llm.chat(
                    messages=self._full_messages(),
                    tools=self._tool_schemas(),
                    on_token=on_token,
                    on_reasoning=on_reasoning,
                )
                duration_ms = int((time.monotonic() - started) * 1000)
                self.last_finish_reason = getattr(resp, "finish_reason", None)
                meta = {
                    "model": getattr(self.llm, "model", None),
                    "usage": {
                        "prompt_tokens": int(getattr(resp, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(getattr(resp, "completion_tokens", 0) or 0),
                    },
                    "finish_reason": self.last_finish_reason,
                    "duration_ms": duration_ms,
                }

                # The reply hit the output limit. A tool call may be cut off
                # mid-JSON, so never run it: answer the call with an error and
                # let the model retry with a smaller call.
                if self.last_finish_reason == "length" and resp.tool_calls:
                    self._record_message(resp.message, meta=meta)
                    for tc in resp.tool_calls:
                        content = _LENGTH_ERROR.format(name=tc.name or "tool")
                        self._record_tool_result(
                            tc, content, status="error", duration_ms=0, turn=turn, step=step,
                        )
                    self._emit_step_end(turn, step, "length")
                    self.context.maybe_compress(self.messages, self.llm)
                    continue

                # no tool calls -> LLM is done, return text
                if not resp.tool_calls:
                    self._record_message(resp.message, meta=meta)
                    self._emit_step_end(turn, step, "completed")
                    self._emit_turn_end(turn, step, "completed")
                    status = "completed"
                    return resp.content

                # tool calls -> record the assistant message, then execute
                self._assistant_seq = self._record_message(resp.message, meta=meta)
                self._execute_tool_batch(turn, step, resp.tool_calls, on_tool)
                self._emit_step_end(turn, step, "completed")
                self.context.maybe_compress(self.messages, self.llm)

            self._emit_turn_end(turn, self._step, "max_rounds")
            status = "max_rounds"
            return "(reached maximum tool-call rounds)"
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        except BaseException:
            status = "failed"
            raise
        finally:
            if not self._turn_closed:
                if (
                    not self._step_end_written and self._step_has_start
                    and self._step >= 1
                ):
                    self._emit_step_end(turn, self._step, status)
                self._emit_turn_end(turn, self._step, status)
            if not self._shared_log:
                self.persist_runtime()

    def resume_turn(self, on_token=None, on_tool=None, on_reasoning=None) -> str:
        """Continue an unclosed turn from where the log stops.

        Returns the final assistant text when the turn completes (or a short
        status string when there is nothing to resume / it cannot finish).
        """
        if self._shared_log:
            return "(no unfinished turn to resume)"
        self._refresh_memory()
        self._refresh_session_memory()
        info = inspect_open_turn(self.session_log)
        if info is None:
            status = self.pending_resume_info()
            last_status = status.get("status")
            if last_status in ("interrupted", "failed"):
                return f"(last turn ended with status {last_status}; start a new message instead)"
            return "(no unfinished turn to resume)"
        self._rebuild_messages()
        turn = info["turn"]
        step = info["step"]
        phase = info["phase"]
        self._turn = turn
        self._turn_closed = False

        if phase == "final_pending_close":
            self._step = step
            self._step_has_start = True
            self._step_end_written = step in info.get("step_ends", {})
            if not self._step_end_written:
                self._emit_step_end(turn, step, "completed")
            self._emit_turn_end(turn, step, "completed")
            if not self._shared_log:
                self.persist_runtime()
            assistant = info.get("assistant") or {}
            content = assistant.get("content")
            return content if isinstance(content, str) else ""

        if phase == "model_pending":
            self._step = step
            self._step_has_start = bool(info.get("step_started"))
            self._step_end_written = False
            steps_used = step - 1 if info.get("step_started") else info.get("max_step", 0)
            return self._drive_turn(
                turn, start_step=step, steps_used=steps_used,
                step_started=bool(info.get("step_started")),
                on_token=on_token, on_tool=on_tool, on_reasoning=on_reasoning,
            )

        assistant = info.get("assistant") or {}
        self._assistant_seq = assistant.get("seq") if isinstance(assistant.get("seq"), int) else None
        self._step = step
        self._step_has_start = True
        self._step_end_written = step in info.get("step_ends", {})

        if phase == "tools_pending":
            calls_by_id = {}
            for call in assistant.get("tool_calls") or []:
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    calls_by_id[call["id"]] = call
            for call_id, name in info.get("pending_calls") or []:
                call = calls_by_id.get(call_id) or {}
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                raw_args = function.get("arguments")
                try:
                    arguments = json.loads(raw_args) if isinstance(raw_args, str) else {}
                except ValueError:
                    arguments = None
                tc = ToolCall(id=call_id, name=name, arguments=arguments if isinstance(arguments, dict) else {})
                if on_tool:
                    on_tool(tc.name, tc.arguments)
                if assistant.get("finish_reason") == "length":
                    result = _LENGTH_ERROR.format(name=tc.name or "tool")
                    status = "error"
                elif not isinstance(arguments, dict):
                    result = f"Error: bad arguments for {tc.name}"
                    status = "error"
                else:
                    started = time.monotonic()
                    result = self._recover_tool(turn, step, tc, info.get("tool_starts", {}).get(call_id))
                    duration_ms = int((time.monotonic() - started) * 1000)
                    status = self._result_status(result)
                    self._record_tool_result(
                        tc, result, status=status, duration_ms=duration_ms, turn=turn, step=step,
                    )
                    continue
                self._record_tool_result(tc, result, status=status, duration_ms=0, turn=turn, step=step)
            self._rebuild_messages()
            if not self._step_end_written:
                self._emit_step_end(turn, step, "completed")
            return self._drive_turn(
                turn, start_step=step + 1, steps_used=step,
                on_token=on_token, on_tool=on_tool, on_reasoning=on_reasoning,
            )

        # results_complete: all tool replies exist; close the step if needed
        if not self._step_end_written:
            self._emit_step_end(turn, step, "completed")
        return self._drive_turn(
            turn, start_step=step + 1, steps_used=step,
            on_token=on_token, on_tool=on_tool, on_reasoning=on_reasoning,
        )

    def _recover_tool(self, turn: int, step: int, tc: ToolCall, start_record: dict | None) -> str:
        """Resolve one tool call whose result never reached the log."""
        tool = self._tool_by_name.get(tc.name)
        if tool is None:
            return f"Error: unknown tool '{tc.name}'"
        if bool(getattr(tool, "retry_safe", False)):
            return self._exec_tool(tc)
        if tc.name in ("write_file", "edit_file") and isinstance(start_record, dict):
            effect = start_record.get("effect")
            verdict, path = classify_effect(effect)
            if verdict == "applied":
                if path is not None:
                    from .tools.edit import _changed_files

                    _changed_files.add(str(path))
                path_text = effect.get("path") if isinstance(effect, dict) else None
                return (
                    f"Recovered after interruption: {tc.name} on {path_text} had already "
                    "taken effect (file content matches the intended target)."
                )
            if verdict == "retry":
                seq = start_record.get("seq")
                return self._exec_tool(tc, mutation_meta={
                    "session_id": self.session_log.session_id,
                    "call_id": tc.id,
                    "seq": seq,
                })
            if verdict == "conflict":
                path_text = effect.get("path") if isinstance(effect, dict) else None
                return (
                    f"Error: file {path_text} changed since the interrupted {tc.name}; its "
                    "content matches neither the pre-call version nor the intended target, "
                    "so it was not re-applied. Inspect the file before retrying."
                )
        return UNKNOWN_TOOL_RESULT

    def _pre_hooks(self, tc) -> str | None:
        """PreToolUse hooks, fired before consent. A string return blocks the
        call and becomes the tool result the model sees; None lets it through."""
        if self.hooks is None:
            return None
        return self.hooks.run_pre(tc.name, tc.arguments)

    def _post_hooks(self, tc, result: str):
        """PostToolUse hooks observe a finished call; they can never block."""
        if self.hooks is not None:
            self.hooks.run_post(tc.name, tc.arguments, result)

    def _permit(self, tc) -> str | None:
        """Consent check for one call. None means go ahead; a string is the
        refusal, returned as the tool result instead of executing."""
        # plan mode outranks consent, even --yes: while it's on nothing mutates
        if self.plan_mode and tc.name not in Permission.READ_ONLY:
            return (
                "Plan mode is on, so this call was refused: plan mode is "
                "read-only. Do not retry it. Keep investigating with the "
                "read-only tools, then present the plan and stop. The user can "
                'approve it by typing "approve", or exit plan mode with /plan.'
            )
        if self.permission is None:
            return None
        return self.permission.check(tc.name, tc.arguments)

    def _exec_tool(self, tc, mutation_meta: dict | None = None) -> str:
        """Execute a single tool call, returning the result string."""
        tool = self._tool_by_name.get(tc.name)
        if tool is None:
            return f"Error: unknown tool '{tc.name}'"
        # validate arguments first so a TypeError raised *inside* the tool isn't
        # mislabelled as a bad-arguments error from the caller
        try:
            inspect.signature(tool.execute).bind(**tc.arguments)
        except TypeError as e:
            return f"Error: bad arguments for {tc.name}: {e}"
        # a tool that blows up gets reported back as text, never kills the loop
        token = bind_broker(self.sandbox)
        mutation_token = checkpoints.bind_mutation(**mutation_meta) if mutation_meta else None
        try:
            try:
                return tool.execute(**tc.arguments)
            except Exception as e:  # noqa: BLE001
                return f"Error executing {tc.name}: {e}"
        finally:
            if mutation_token is not None:
                checkpoints.reset_mutation(mutation_token)
            reset_broker(token)

    def _execute_tool_batch(self, turn: int, step: int, tool_calls, on_tool=None) -> None:
        """Consent, write-ahead tool_start events, execute, record results."""
        for tc in tool_calls:
            if on_tool:
                on_tool(tc.name, tc.arguments)

        # hooks and consent are settled up front on this thread: prompting
        # from pool workers would interleave several prompts on one terminal
        presults = [self._pre_hooks(tc) or self._permit(tc) for tc in tool_calls]
        allowed = [(i, tc) for i, tc in enumerate(tool_calls) if presults[i] is None]

        # write-ahead intent log: every tool_start in the batch is flushed
        # before any tool runs, so a crash always leaves a trace of what may
        # have executed
        start_seqs: dict[str, int] = {}
        for _i, tc in allowed:
            tool = self._tool_by_name.get(tc.name)
            effect = compute_effect(tc.name, tc.arguments)
            fields = {
                "tool_call_id": tc.id,
                "tool": tc.name,
                "args_digest": args_digest(tc.arguments),
                "mutating": bool(getattr(tool, "mutating", True)) if tool is not None else True,
                "retry_safe": bool(getattr(tool, "retry_safe", False)) if tool is not None else False,
                "reversible": bool(getattr(tool, "reversible", False)) if tool is not None else False,
            }
            if effect is not None:
                fields["effect"] = {"call_id": tc.id, **effect}
            start_seqs[tc.id] = self._event("tool_start", turn=turn, step=step, **fields)

        recorded: set[int] = set()
        try:
            if len(allowed) == 1:
                i, tc = allowed[0]
                started = time.monotonic()
                result = self._exec_tool(tc, mutation_meta={
                    "session_id": self.session_log.session_id,
                    "call_id": tc.id,
                    "seq": start_seqs[tc.id],
                })
                duration_ms = int((time.monotonic() - started) * 1000)
                self._post_hooks(tc, result)
                self._record_tool_result(
                    tc, result, duration_ms=duration_ms, turn=turn, step=step,
                )
                recorded.add(i)
            elif len(allowed) > 1:
                from .tools.bash import get_tracked_cwd, set_tracked_cwd

                # the tracked cwd is thread-local, so pool workers would otherwise
                # start from the launch directory: hand the session cwd in, and merge
                # any cd back in call order so the batch behaves like a sequence
                session_cwd = get_tracked_cwd()

                def run(index, tc, base_cwd):
                    is_bash = tc.name == "bash"
                    if is_bash and base_cwd is not None:
                        set_tracked_cwd(base_cwd)
                    started_at = time.monotonic()
                    out = self._exec_tool(tc, mutation_meta={
                        "session_id": self.session_log.session_id,
                        "call_id": tc.id,
                        "seq": start_seqs[tc.id],
                    })
                    duration = int((time.monotonic() - started_at) * 1000)
                    if not is_bash:
                        return index, out, None, duration
                    cwd_after = get_tracked_cwd()
                    return index, out, cwd_after if cwd_after != base_cwd else None, duration

                batch_results: dict[int, str] = {}
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    futures = {
                        pool.submit(run, i, tc, session_cwd): (i, tc)
                        for i, tc in allowed
                    }
                    for future in concurrent.futures.as_completed(futures):
                        i, tc = futures[future]
                        _idx, result, worker_cwd, duration_ms = future.result()
                        if worker_cwd is not None:
                            session_cwd = worker_cwd
                            set_tracked_cwd(worker_cwd)
                        batch_results[i] = result
                        self._record_tool_result(
                            tc, result, duration_ms=duration_ms, turn=turn, step=step,
                        )
                        recorded.add(i)
                for i, tc in allowed:
                    if i in batch_results:
                        self._post_hooks(tc, batch_results[i])
        except KeyboardInterrupt:
            # Ctrl+C mid-execution would leave the assistant tool_calls
            # message without replies, poisoning the next request; backfill
            self._answer_pending_tool_calls(tool_calls, turn=turn, step=step)
            raise

        # blocked calls (hooks / plan mode / consent) still need a reply
        for i, tc in enumerate(tool_calls):
            if i not in recorded and presults[i] is not None:
                self._record_tool_result(
                    tc, presults[i], status="error", duration_ms=0, turn=turn, step=step,
                )
        if len(tool_calls) > 1:
            self._order_batch_messages(tool_calls)
        if any(tc.name == "todo_write" for tc in tool_calls):
            self.persist_runtime()

    def _order_batch_messages(self, tool_calls) -> None:
        """Keep tool replies in assistant tool_calls order in the live view."""
        ids = [tc.id for tc in tool_calls]
        by_id = {}
        for message in self.messages:
            if message.get("role") == "tool" and message.get("tool_call_id") in ids:
                by_id.setdefault(message["tool_call_id"], message)
        if len(by_id) < len(ids):
            return
        positions = [
            i for i, message in enumerate(self.messages)
            if message.get("role") == "tool" and message.get("tool_call_id") in ids
        ]
        if not positions or len(positions) != len(ids):
            return
        ordered = [by_id[call_id] for call_id in ids]
        start = positions[0]
        self.messages[start:start + len(ordered)] = ordered

    def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
        """Run multiple tool calls concurrently using threads (no log writes).

        Kept as a standalone helper for callers that execute a batch directly.
        """
        from .tools.bash import get_tracked_cwd, set_tracked_cwd

        for tc in tool_calls:
            if on_tool:
                on_tool(tc.name, tc.arguments)

        results = [self._pre_hooks(tc) or self._permit(tc) for tc in tool_calls]
        session_cwd = get_tracked_cwd()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            def run(i, tc, base_cwd):
                is_bash = tc.name == "bash"
                if is_bash and base_cwd is not None:
                    set_tracked_cwd(base_cwd)
                out = self._exec_tool(tc)
                if not is_bash:
                    return i, out, None
                cwd_after = get_tracked_cwd()
                # only a worker that actually moved the dir reports back; a
                # sibling that merely inherited the base must not revert a cd
                return i, out, cwd_after if cwd_after != base_cwd else None

            futures = {
                i: pool.submit(run, i, tc, session_cwd)
                for i, tc in enumerate(tool_calls)
                if results[i] is None
            }
            for i, future in futures.items():
                i, results[i], worker_cwd = future.result()
                if worker_cwd is not None:
                    session_cwd = worker_cwd
                    set_tracked_cwd(worker_cwd)
        for i in futures:
            self._post_hooks(tool_calls[i], results[i])
        return results

    def _answer_pending_tool_calls(self, tool_calls, *, turn: int | None = None, step: int | None = None):
        """Backfill a tool reply for every call that didn't get one.

        OpenAI-compatible APIs reject a request where an assistant message has
        tool_calls without a matching tool reply for each id, so this keeps the
        history valid when execution is interrupted partway through.
        """
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
        for tc in tool_calls:
            call_id = getattr(tc, "id", None)
            if call_id in answered:
                continue
            record = self._tool_result_record(tc)
            record["content"] = "[interrupted]"
            record["duration_ms"] = 0
            record["status"] = "interrupted"
            self._record(
                record,
                turn=self._turn if turn is None else turn,
                step=self._step if step is None else step,
            )
            answered.add(call_id)

    def reset(self):
        """Clear conversation history and fold state."""
        self.messages.clear()
        self.context.reset()
        # a user-visible reset must not leak the dead conversation's checklist
        # into the next system prompt
        todo = self._tool_by_name.get("todo_write")
        if isinstance(todo, TodoWriteTool):
            todo._tasks = []
