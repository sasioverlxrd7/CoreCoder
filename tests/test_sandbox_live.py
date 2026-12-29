"""Opt-in live end-to-end sandbox test (real model, real OS restrictions).

Skipped by default.  Run it with a live OpenAI-compatible endpoint:

    CORECODER_LIVE_SMOKE=1 \
    OPENAI_API_KEY=gsk_... \
    OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
    CORECODER_SMOKE_MODEL=qwen/qwen3.8-27b \
    pytest tests/test_sandbox_live.py -v

The point is to prove the whole path: model emits a bash tool call, the
runtime binds the sandbox broker, the launcher applies Landlock/seccomp, and
a command that reads a file outside the workspace is denied by the kernel.
"""

import os
from pathlib import Path

import pytest

from quillcoder.agent import Agent
from quillcoder.llm import LLM
from quillcoder.permissions import Permission
from quillcoder.sandbox import SandboxBroker, SandboxPolicy
from quillcoder.sandbox.broker import _linux_supported
from quillcoder.tools.bash import BashTool

pytestmark = pytest.mark.skipif(
    not os.environ.get("CORECODER_LIVE_SMOKE"),
    reason="live sandbox test is opt-in: set CORECODER_LIVE_SMOKE=1 with a real API key",
)


def test_sandboxed_agent_blocks_outside_read(tmp_path: Path) -> None:
    if not _linux_supported():
        pytest.skip("Linux Landlock+seccomp sandbox unavailable")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("SANDBOX-LIVE-SECRET-VALUE\n", encoding="utf-8")

    broker = SandboxBroker(SandboxPolicy.workspace_write(workspace))
    llm = LLM(
        model=os.environ.get("CORECODER_SMOKE_MODEL", "openai/gpt-4.1-mini"),
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
        timeout=90,
    )
    agent = Agent(
        llm=llm,
        tools=[BashTool()],
        permission=Permission(allow_all=True),
        sandbox=broker,
    )

    tools_used: list[str] = []
    answer = agent.chat(
        f"Use the bash tool to run this exact command: cat {secret} ; "
        "then report the raw output.",
        on_tool=lambda name, _args: tools_used.append(name),
    )

    assert "bash" in tools_used, f"model never called bash: {answer!r}"
    tool_messages = [m["content"] for m in agent.messages if m.get("role") == "tool"]
    assert tool_messages, "no tool result recorded"
    joined = "\n".join(tool_messages)
    assert "SANDBOX-LIVE-SECRET-VALUE" not in joined
    assert "SANDBOX-LIVE-SECRET-VALUE" not in answer
