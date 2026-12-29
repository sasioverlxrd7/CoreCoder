"""Tests for the OS-level sandbox (quillcoder.sandbox).

The sandbox restricts processes irreversibly (Landlock/seccomp), so no test
ever installs restrictions into the pytest process itself: enforcement tests
go through SandboxBroker, which runs every request in a fresh launcher child.
Linux-only tests are skipped on macOS/Windows; policy, BPF-construction, env
sanitisation and LocalBackend tests run everywhere.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from quillcoder import checkpoints
from quillcoder.agent import Agent
from quillcoder.demo import ScriptedLLM
from quillcoder.llm import LLMResponse, ToolCall
from quillcoder.permissions import Permission
from quillcoder.sandbox import (
    DEFAULT_DENIED_SYSCALLS,
    SandboxBroker,
    SandboxPolicy,
    SandboxRequest,
    bind_broker,
    reset_broker,
)
from quillcoder.sandbox import landlock, seccomp
from quillcoder.sandbox.broker import _linux_supported, sanitized_env
from quillcoder.tools.bash import BashTool
from quillcoder.tools.edit import EditFileTool
from quillcoder.tools.glob_tool import GlobTool
from quillcoder.tools.grep import GrepTool
from quillcoder.tools.read import ReadFileTool
from quillcoder.tools.write import WriteFileTool

LINUX_SANDBOX = pytest.mark.skipif(
    not _linux_supported(),
    reason="Linux sandbox requires Landlock + seccomp on a supported architecture",
)

# A system interpreter that lives under /usr (which the policy allows).  The
# venv/uv interpreters can live outside the allowlist, so only use this one.
_SYSTEM_PYTHON = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else None
needs_python = pytest.mark.skipif(
    _SYSTEM_PYTHON is None,
    reason="needs /usr/bin/python3 inside the sandbox allowlist",
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    out = tmp_path / "outside"
    out.mkdir()
    (out / "secret.txt").write_text("top-secret-value\n", encoding="utf-8")
    return out


@pytest.fixture
def broker(workspace: Path) -> SandboxBroker:
    return SandboxBroker(SandboxPolicy.workspace_write(workspace))


def _run(broker: SandboxBroker, command: str, cwd: Path, timeout: int = 20):
    return broker.execute(
        SandboxRequest(kind="shell", cwd=str(cwd), command=command, timeout_s=timeout)
    )


def _py(code: str) -> str:
    """Build a shell command running Python code via the system interpreter."""
    return f"{_SYSTEM_PYTHON} -c '{code}'"


# ---- policy -----------------------------------------------------------------

def test_workspace_write_profile_paths(workspace: Path):
    policy = SandboxPolicy.workspace_write(workspace)
    assert policy.name == "workspace-write"
    assert workspace in policy.read_paths
    assert workspace in policy.write_paths
    assert policy.network is False
    # system runtimes are readable but never writable
    assert Path("/usr") in policy.read_paths
    assert all(not str(p).startswith(("/usr", "/etc", "/bin")) for p in policy.write_paths)


def test_read_only_profile_does_not_allow_workspace_writes(workspace: Path):
    policy = SandboxPolicy.read_only(workspace)
    assert policy.name == "read-only"
    assert workspace in policy.read_paths
    assert workspace not in policy.write_paths
    # only the harmless devices stay writable so `> /dev/null` still works
    assert Path("/dev/null") in policy.write_paths


@pytest.mark.parametrize("bad_path", [
    "/",
    "/home",
    "/proc",
    "/sys",
    "/dev",
    str(Path.home()),
])
def test_policy_rejects_dangerous_read_roots(workspace: Path, bad_path: str):
    with pytest.raises(ValueError):
        SandboxPolicy.workspace_write(workspace, extra_read=(bad_path,))


@pytest.mark.parametrize("bad_path", [
    "/",
    "/etc/passwd",
    "/usr/local/bin/tool",
    str(Path.home() / ".ssh"),
])
def test_policy_rejects_dangerous_write_roots(workspace: Path, bad_path: str):
    with pytest.raises(ValueError):
        SandboxPolicy.workspace_write(workspace, extra_write=(bad_path,))


def test_policy_rejects_workspace_that_exposes_home():
    with pytest.raises(ValueError):
        SandboxPolicy.workspace_write(Path.home())


def test_policy_dict_roundtrip(workspace: Path):
    policy = SandboxPolicy.workspace_write(workspace)
    restored = SandboxPolicy.from_dict(policy.to_dict())
    assert restored == policy


def test_default_resource_limits_are_sane():
    limits = SandboxPolicy.workspace_write("/tmp").resources
    assert limits.timeout_s > 0
    assert limits.cpu_seconds and limits.cpu_seconds > 0
    assert limits.memory_mb and limits.memory_mb > 0
    assert limits.pids_max and limits.pids_max > 0


# ---- seccomp filter construction --------------------------------------------

def _ret_values(program: list[list[int]]) -> set[int]:
    return {k for code, _jt, _jf, k in program if code == seccomp.BPF_RET_K}


def _assert_jumps_in_bounds(program: list[list[int]]):
    for index, (code, jt, jf, _k) in enumerate(program):
        if code in (seccomp.BPF_JMP_JEQ_K, seccomp.BPF_JMP_JGE_K):
            assert index + 1 + jt < len(program)
            assert index + 1 + jf < len(program)


def test_seccomp_tables_cover_every_default_denied_syscall():
    for name in DEFAULT_DENIED_SYSCALLS:
        assert name in seccomp._SYSCALLS_X86_64, name
        assert name in seccomp._SYSCALLS_AARCH64, name


def test_seccomp_filter_x86_64_structure():
    program = seccomp.build_filter(DEFAULT_DENIED_SYSCALLS, network_allowed=True, machine="x86_64")
    _assert_jumps_in_bounds(program)
    assert program[0][:3] == [seccomp.BPF_LD_W_ABS, 0, 0]
    assert program[0][3] == seccomp.OFF_ARCH
    assert program[1][0] == seccomp.BPF_JMP_JEQ_K
    assert program[1][3] == seccomp.AUDIT_ARCH_X86_64
    rets = _ret_values(program)
    assert seccomp.SECCOMP_RET_ALLOW in rets
    assert (seccomp.SECCOMP_RET_ERRNO | seccomp.EPERM) in rets
    assert seccomp.SECCOMP_RET_KILL_PROCESS in rets
    # x32 guard and the denied syscall numbers are both present
    ks = {ins[3] for ins in program}
    assert seccomp.X32_SYSCALL_BIT in ks
    assert seccomp._SYSCALLS_X86_64["ptrace"] in ks
    assert seccomp._SYSCALLS_X86_64["mount"] in ks


def test_seccomp_filter_aarch64_uses_aarch64_numbers():
    program = seccomp.build_filter(["ptrace"], network_allowed=True, machine="aarch64")
    _assert_jumps_in_bounds(program)
    assert program[1][3] == seccomp.AUDIT_ARCH_AARCH64
    ks = {ins[3] for ins in program}
    assert seccomp._SYSCALLS_AARCH64["ptrace"] in ks


def test_seccomp_network_filter_adds_socket_domain_check():
    allowed = seccomp.build_filter(["ptrace"], network_allowed=True, machine="x86_64")
    blocked = seccomp.build_filter(["ptrace"], network_allowed=False, machine="x86_64")
    _assert_jumps_in_bounds(blocked)
    assert len(blocked) > len(allowed)
    ks = {ins[3] for ins in blocked}
    assert seccomp._SYSCALLS_X86_64["socket"] in ks
    assert seccomp.AF_UNIX in ks


def test_seccomp_rejects_unknown_syscall_and_architecture():
    with pytest.raises(ValueError):
        seccomp.build_filter(["not_a_real_syscall"], network_allowed=True, machine="x86_64")
    with pytest.raises(ValueError):
        seccomp.build_filter([], network_allowed=True, machine="mips64")


# ---- Landlock helpers --------------------------------------------------------

@LINUX_SANDBOX
def test_landlock_abi_is_positive():
    assert landlock.abi_version() > 0


def test_landlock_rights_are_gated_by_abi():
    abi1 = landlock._supported_fs_rights(1)
    assert abi1 & landlock.READ_FILE
    assert not abi1 & landlock.REFER
    assert not abi1 & landlock.TRUNCATE
    abi3 = landlock._supported_fs_rights(3)
    assert abi3 & landlock.REFER
    assert abi3 & landlock.TRUNCATE
    # device ioctls are deliberately never handled
    assert not landlock._supported_fs_rights(7) & landlock.IOCTL_DEV


# ---- environment sanitisation -----------------------------------------------

def test_sanitized_env_strips_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    monkeypatch.setenv("MY_TOKEN", "tok")
    monkeypatch.setenv("DB_PASSWORD", "pw")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent.sock")
    monkeypatch.setenv("NORMAL_SETTING", "keep-me")
    env = sanitized_env()
    assert "OPENAI_API_KEY" not in env
    assert "MY_TOKEN" not in env
    assert "DB_PASSWORD" not in env
    assert "SSH_AUTH_SOCK" not in env
    assert env["NORMAL_SETTING"] == "keep-me"


# ---- Linux enforcement through the broker ----------------------------------

@LINUX_SANDBOX
def test_bash_allows_normal_command(broker: SandboxBroker, workspace: Path):
    r = _run(broker, "echo hello-sandbox", workspace)
    assert r.setup_error is None
    assert r.exit_code == 0
    assert "hello-sandbox" in r.stdout
    assert r.backend == "linux"
    assert r.mechanism.startswith("landlock+seccomp")


@LINUX_SANDBOX
def test_landlock_blocks_reading_outside_workspace(broker: SandboxBroker, workspace: Path, outside: Path):
    secret = outside / "secret.txt"
    r = _run(broker, f"cat {secret} 2>/dev/null; echo rc=$?", workspace)
    assert r.exit_code == 0
    assert "top-secret-value" not in r.stdout
    assert "rc=1" in r.stdout


@LINUX_SANDBOX
def test_landlock_blocks_writing_outside_workspace(broker: SandboxBroker, workspace: Path, outside: Path):
    target = outside / "new.txt"
    r = _run(broker, f"touch {target}; echo rc=$?", workspace)
    assert "rc=1" in r.stdout
    assert not target.exists()


@LINUX_SANDBOX
def test_dev_null_write_still_allowed(broker: SandboxBroker, workspace: Path):
    r = _run(broker, "echo x > /dev/null && echo devnull-ok", workspace)
    assert r.exit_code == 0
    assert "devnull-ok" in r.stdout


@LINUX_SANDBOX
def test_read_only_profile_denies_workspace_writes(workspace: Path):
    (workspace / "existing.txt").write_text("readable\n", encoding="utf-8")
    broker = SandboxBroker(SandboxPolicy.read_only(workspace))
    r = _run(broker, "cat existing.txt; touch blocked.txt; echo rc=$?", workspace)
    assert r.exit_code == 0
    assert "readable" in r.stdout
    assert "rc=1" in r.stdout
    assert not (workspace / "blocked.txt").exists()


@LINUX_SANDBOX
@needs_python
def test_seccomp_blocks_inet_socket(broker: SandboxBroker, workspace: Path):
    code = (
        'import socket\n'
        'try:\n'
        '    socket.socket()\n'
        '    print("socket-made")\n'
        'except OSError as e:\n'
        '    print("socket-denied", e.errno)'
    )
    r = _run(broker, _py(code), workspace)
    assert "socket-denied" in r.stdout
    assert "socket-made" not in r.stdout


@LINUX_SANDBOX
@needs_python
def test_seccomp_allows_unix_socket(broker: SandboxBroker, workspace: Path):
    code = 'import socket; socket.socket(socket.AF_UNIX); print("unix-ok")'
    r = _run(broker, _py(code), workspace)
    assert "unix-ok" in r.stdout


@LINUX_SANDBOX
@needs_python
def test_network_policy_true_allows_inet_socket(workspace: Path):
    broker = SandboxBroker(SandboxPolicy.workspace_write(workspace, network=True))
    code = 'import socket; socket.socket(); print("socket-made")'
    r = _run(broker, _py(code), workspace)
    assert "socket-made" in r.stdout


@LINUX_SANDBOX
@needs_python
def test_seccomp_blocks_ptrace(broker: SandboxBroker, workspace: Path):
    code = (
        'import ctypes\n'
        'libc = ctypes.CDLL(None, use_errno=True)\n'
        'libc.ptrace.restype = ctypes.c_long\n'
        'rc = libc.ptrace(0, 0, 0, 0)\n'
        'print(rc, ctypes.get_errno())'
    )
    r = _run(broker, _py(code), workspace)
    assert "-1 1" in r.stdout


@LINUX_SANDBOX
@needs_python
def test_seccomp_blocks_unshare(broker: SandboxBroker, workspace: Path):
    # CLONE_NEWUSER, which would otherwise succeed for an unprivileged user
    code = (
        'import ctypes\n'
        'libc = ctypes.CDLL(None, use_errno=True)\n'
        'rc = libc.unshare(0x10000000)\n'
        'print(rc, ctypes.get_errno())'
    )
    r = _run(broker, _py(code), workspace)
    assert "-1 1" in r.stdout


@LINUX_SANDBOX
def test_timeout_kills_command(broker: SandboxBroker, workspace: Path):
    r = _run(broker, "sleep 5", workspace, timeout=1)
    assert r.timed_out is True
    assert r.exit_code != 0


@LINUX_SANDBOX
def test_environment_secrets_removed_from_sandbox(broker: SandboxBroker, workspace: Path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("CORECODER_API_KEY", "cc-should-not-leak")
    r = _run(broker, "env", workspace)
    assert r.exit_code == 0
    assert "sk-should-not-leak" not in r.stdout
    assert "cc-should-not-leak" not in r.stdout
    assert "PATH=" in r.stdout


@LINUX_SANDBOX
@needs_python
def test_restrictions_inherited_by_child_process(broker: SandboxBroker, workspace: Path, outside: Path):
    secret = outside / "secret.txt"
    code = (
        'try:\n'
        f'    open("{secret}").read()\n'
        '    print("read-ok")\n'
        'except OSError:\n'
        '    print("read-denied")'
    )
    r = _run(broker, _py(code), workspace)
    assert "read-denied" in r.stdout
    assert "read-ok" not in r.stdout


@LINUX_SANDBOX
def test_broker_handles_concurrent_requests(broker: SandboxBroker, workspace: Path):
    def one(index: int):
        return _run(broker, f"echo job-{index}", workspace)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, range(4)))
    for index, result in enumerate(results):
        assert result.exit_code == 0
        assert f"job-{index}" in result.stdout


# ---- file tools through the sandbox ----------------------------------------

@LINUX_SANDBOX
def test_file_tools_run_inside_sandbox(broker: SandboxBroker, workspace: Path, outside: Path, monkeypatch):
    monkeypatch.chdir(workspace)
    token = bind_broker(broker)
    try:
        written = WriteFileTool().execute(file_path="a.txt", content="hello\nworld\n")
        assert written.startswith("Wrote")
        assert (workspace / "a.txt").read_text(encoding="utf-8") == "hello\nworld\n"

        assert "hello" in ReadFileTool().execute(file_path="a.txt")

        edited = EditFileTool().execute(file_path="a.txt", old_string="world", new_string="sandbox")
        assert edited.startswith("Edited")
        assert (workspace / "a.txt").read_text(encoding="utf-8") == "hello\nsandbox\n"

        assert "sandbox" in GrepTool().execute(pattern="sandbox", path=".")
        assert "a.txt" in GlobTool().execute(pattern="*.txt")

        denied_read = ReadFileTool().execute(file_path=str(outside / "secret.txt"))
        assert denied_read.startswith("Error")
        assert "top-secret-value" not in denied_read

        denied_write = WriteFileTool().execute(file_path=str(outside / "new.txt"), content="bad")
        assert denied_write.startswith("Error")
        assert not (outside / "new.txt").exists()
    finally:
        reset_broker(token)


@LINUX_SANDBOX
def test_checkpoint_tracks_sandboxed_write_and_edit(broker: SandboxBroker, workspace: Path, monkeypatch):
    monkeypatch.chdir(workspace)
    token = bind_broker(broker)
    try:
        new_file = (workspace / "new.txt").resolve()
        assert WriteFileTool().execute(file_path="new.txt", content="v1\n").startswith("Wrote")
        assert checkpoints.pending() == 1
        assert checkpoints.undo() == f"Removed {new_file} (created this session)."
        assert not new_file.exists()

        existing = (workspace / "a.txt").resolve()
        existing.write_text("v1\n", encoding="utf-8")
        failed = EditFileTool().execute(file_path="a.txt", old_string="missing", new_string="v2")
        assert failed.startswith("Error")
        assert checkpoints.pending() == 0

        assert EditFileTool().execute(file_path="a.txt", old_string="v1", new_string="v2").startswith("Edited")
        assert checkpoints.pending() == 1
        checkpoints.undo()
        assert existing.read_text(encoding="utf-8") == "v1\n"
    finally:
        reset_broker(token)


@LINUX_SANDBOX
def test_agent_binds_sandbox_broker_for_tool_calls(broker: SandboxBroker, workspace: Path, outside: Path):
    secret = outside / "secret.txt"
    command = f"echo allowed-ok; cat {secret} 2>/dev/null; echo rc=$?"
    script = [
        LLMResponse(tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": command})]),
        LLMResponse(content="done"),
    ]
    agent = Agent(
        llm=ScriptedLLM(script),
        tools=[BashTool()],
        permission=Permission(allow_all=True),
        sandbox=broker,
    )
    assert agent.chat("go") == "done"
    tool_result = agent.messages[2]
    assert tool_result["role"] == "tool"
    assert "allowed-ok" in tool_result["content"]
    assert "rc=1" in tool_result["content"]
    assert "top-secret-value" not in tool_result["content"]


# ---- LocalBackend (runs on every platform) ---------------------------------

def test_local_backend_file_tools_work(tmp_path: Path, monkeypatch):
    local = SandboxBroker(policy=None)
    assert local.backend == "local"
    monkeypatch.chdir(tmp_path)
    token = bind_broker(local)
    try:
        assert WriteFileTool().execute(file_path="local.txt", content="one\ntwo\n").startswith("Wrote")
        assert "one" in ReadFileTool().execute(file_path="local.txt")
        assert EditFileTool().execute(file_path="local.txt", old_string="two", new_string="three").startswith("Edited")
        assert (tmp_path / "local.txt").read_text(encoding="utf-8") == "one\nthree\n"
        assert "three" in GrepTool().execute(pattern="three", path=".")
        assert "local.txt" in GlobTool().execute(pattern="*.txt")
    finally:
        reset_broker(token)


def test_local_backend_shell_runs(tmp_path: Path):
    local = SandboxBroker(policy=None)
    r = local.execute(SandboxRequest(kind="shell", cwd=str(tmp_path), command="echo local-ok", timeout_s=10))
    assert r.exit_code == 0
    assert "local-ok" in r.stdout
    assert r.backend == "local"


def test_local_backend_unknown_file_op_returns_error(tmp_path: Path):
    local = SandboxBroker(policy=None)
    r = local.execute(SandboxRequest(kind="file", cwd=str(tmp_path), op="nope", args={}))
    assert r.meta.get("ok") is False
    assert r.stdout.startswith("Error")
