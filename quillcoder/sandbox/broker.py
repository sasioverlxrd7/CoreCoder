"""Sandbox broker: the boundary between trusted runtime and isolated execution.

Tools build a ``SandboxRequest`` and call the broker bound for the current
agent run.  The broker picks a backend:

- ``linux``: spawn ``python -m quillcoder.sandbox.launcher`` in a new session,
  optionally attach it to a fresh cgroup, send the serialized request +
  policy on stdin, enforce timeout by killing the whole process group, and
  decode the result.  The launcher applies rlimits / no_new_privs / Landlock /
  seccomp and then execve()s the shell command (or runs a file operation).
- ``local``: same Request/Result contract without OS isolation (non-Linux
  platforms, or ``--sandbox`` not enabled).  Existing behaviour is preserved.

The broker itself is an in-process object for now.  Its ``execute`` method is
the seam: replacing the internals with a persistent single-threaded zygote
later will not change tools or the runtime.
"""

from __future__ import annotations

import contextvars
import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass, field

from . import file_ops, landlock, seccomp
from .policy import SandboxPolicy
from .resources import CgroupHandle, CgroupManager

SETUP_ERROR_EXIT = 125
SETUP_ERROR_PREFIX = "[sandbox] "

_SECRET_ENV_PREFIXES = ("CORECODER_", "OPENAI_", "DEEPSEEK_", "ANTHROPIC_")
_SECRET_ENV_SUFFIXES = ("_API_KEY", "_SECRET_KEY", "_ACCESS_KEY", "_TOKEN", "_PASSWORD")
_SECRET_ENV_NAMES = frozenset({"SSH_AUTH_SOCK", "GPG_AGENT_INFO"})


@dataclass
class SandboxRequest:
    kind: str  # "shell" | "file"
    cwd: str
    command: str | None = None
    op: str | None = None
    args: dict = field(default_factory=dict)
    timeout_s: int | None = None


@dataclass
class SandboxResult:
    exit_code: int | None = 0
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    backend: str = "local"
    mechanism: str = "none"
    meta: dict = field(default_factory=dict)
    setup_error: str | None = None


def sanitized_env() -> dict[str, str]:
    """Environment for sandboxed children: strip model/cloud credentials and
    credential-bearing agent sockets so `env` cannot read them."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        name = key.upper()
        if name in _SECRET_ENV_NAMES:
            continue
        if name.startswith(_SECRET_ENV_PREFIXES):
            continue
        if name.endswith(_SECRET_ENV_SUFFIXES) or "SECRET" in name or "PASSWORD" in name:
            continue
        if name in {"OPENAI_API_KEY"}:
            continue
        env[key] = value
    return env


def _linux_supported() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    if not seccomp.arch_supported():
        return False
    return landlock.abi_version() > 0


class SandboxBroker:
    def __init__(self, policy: SandboxPolicy | None = None, backend: str = "auto"):
        self.policy = policy
        if backend not in ("auto", "linux", "local"):
            raise ValueError(f"unknown sandbox backend {backend!r}")
        if backend == "linux" and not _linux_supported():
            raise ValueError("Linux sandbox backend requested but Landlock/seccomp are unavailable")
        if backend == "auto":
            self.backend = "linux" if (policy is not None and _linux_supported()) else "local"
        else:
            self.backend = backend
        self._cgroups = CgroupManager()

    # ---- public API -------------------------------------------------------

    def execute(self, request: SandboxRequest) -> SandboxResult:
        if self.backend == "linux":
            return self._execute_linux(request)
        return self._execute_local(request)

    # ---- local backend ----------------------------------------------------

    def _execute_local(self, request: SandboxRequest) -> SandboxResult:
        if request.kind == "file":
            dispatched = file_ops.dispatch(request.op or "", request.args, request.cwd)
            return SandboxResult(
                exit_code=0,
                stdout=dispatched["message"],
                backend="local",
                mechanism="none",
                meta=dispatched["meta"],
            )
        timeout = self._effective_timeout(request)
        from ..shell import run_shell

        try:
            proc = run_shell(
                request.command or "",
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=request.cwd or None,
            )
            return SandboxResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                backend="local",
                mechanism="none",
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(exit_code=None, timed_out=True, backend="local", mechanism="none")
        except Exception as e:  # noqa: BLE001
            return SandboxResult(exit_code=None, backend="local", mechanism="none", setup_error=str(e))

    # ---- linux backend ----------------------------------------------------

    def _effective_timeout(self, request: SandboxRequest) -> int:
        limit = self.policy.resources.timeout_s if self.policy is not None else None
        if request.timeout_s is None:
            return int(limit or 120)
        if limit:
            return int(min(request.timeout_s, limit))
        return int(request.timeout_s)

    def _execute_linux(self, request: SandboxRequest) -> SandboxResult:
        policy = self.policy
        if policy is None:
            return SandboxResult(backend="linux", mechanism="none", setup_error="no sandbox policy configured")
        timeout = self._effective_timeout(request)
        cgroup = self._cgroups.create(policy.resources)
        try:
            result = self._run_launcher(request, policy, cgroup, timeout)
            if result is None and cgroup is not None:
                # attaching the child to the cgroup failed: fail-closed on the
                # cgroup layer and retry once with the rlimit fallback
                cgroup.cleanup()
                cgroup = None
                result = self._run_launcher(request, policy, None, timeout)
            if result is None:
                return SandboxResult(
                    backend="linux", mechanism="none",
                    setup_error="could not launch sandboxed process",
                )
            return result
        finally:
            if cgroup is not None:
                cgroup.cleanup()

    def _run_launcher(
        self,
        request: SandboxRequest,
        policy: SandboxPolicy,
        cgroup: CgroupHandle | None,
        timeout: int,
    ) -> SandboxResult | None:
        """Spawn one launcher child.  Returns None when the cgroup attach
        failed (caller falls back), otherwise a SandboxResult."""
        payload = json.dumps({
            "request": {
                "kind": request.kind,
                "cwd": request.cwd,
                "command": request.command,
                "op": request.op,
                "args": request.args,
            },
            "policy": policy.to_dict(),
            "cgroup": cgroup is not None,
        }).encode("utf-8")

        cmd = [sys.executable, "-m", "quillcoder.sandbox.launcher"]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=sanitized_env(),
                start_new_session=True,
                close_fds=True,
            )
        except OSError as e:
            return SandboxResult(backend="linux", mechanism="none", setup_error=str(e))

        if cgroup is not None:
            try:
                cgroup.attach(proc.pid)
            except OSError:
                _kill_group(proc)
                try:
                    proc.communicate(timeout=2)
                except Exception:  # noqa: BLE001
                    pass
                return None

        timed_out = False
        try:
            stdout_b, stderr_b = proc.communicate(input=payload, timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            if cgroup is not None:
                cgroup.kill_all()
            try:
                stdout_b, stderr_b = proc.communicate(timeout=5)
            except Exception:  # noqa: BLE001
                stdout_b, stderr_b = b"", b""
        except Exception as e:  # noqa: BLE001
            _kill_group(proc)
            return SandboxResult(backend="linux", mechanism="none", setup_error=str(e))

        stdout = (stdout_b or b"").decode("utf-8", errors="replace")
        stderr = (stderr_b or b"").decode("utf-8", errors="replace")
        mechanism = "landlock+seccomp+" + ("cgroup" if cgroup is not None else "rlimit")

        if request.kind == "file":
            return _decode_file_result(proc.returncode, stdout, stderr, timed_out, mechanism)

        setup_error = None
        if proc.returncode == SETUP_ERROR_EXIT and stderr.startswith(SETUP_ERROR_PREFIX):
            setup_error = stderr.strip()[len(SETUP_ERROR_PREFIX):]
        return SandboxResult(
            exit_code=proc.returncode,
            stdout=stdout,
            stderr="" if setup_error else stderr,
            timed_out=timed_out,
            backend="linux",
            mechanism=mechanism,
            setup_error=setup_error,
        )


def _decode_file_result(
    returncode: int | None,
    stdout: str,
    stderr: str,
    timed_out: bool,
    mechanism: str,
) -> SandboxResult:
    try:
        data = json.loads(stdout) if stdout.strip() else None
    except ValueError:
        data = None
    if isinstance(data, dict) and "setup_error" in data:
        return SandboxResult(backend="linux", mechanism=mechanism, setup_error=str(data["setup_error"]))
    if isinstance(data, dict) and "message" in data:
        return SandboxResult(
            exit_code=0 if not timed_out else None,
            stdout=str(data["message"]),
            stderr=stderr,
            timed_out=timed_out,
            backend="linux",
            mechanism=mechanism,
            meta=data.get("meta") if isinstance(data.get("meta"), dict) else {},
        )
    # launcher died before producing a JSON envelope (crash, seccomp kill, ...)
    detail = stderr.strip() or f"launcher exited with code {returncode}"
    return SandboxResult(
        backend="linux",
        mechanism=mechanism,
        timed_out=timed_out,
        setup_error=detail,
    )


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


# ---- ambient broker bound by the agent runtime -----------------------------

_current: contextvars.ContextVar[SandboxBroker | None] = contextvars.ContextVar(
    "corecoder_sandbox_broker", default=None
)
_default_local: SandboxBroker | None = None


def bind_broker(broker: SandboxBroker | None):
    """Bind ``broker`` to the current execution context; returns a token for
    ``reset_broker``.  Passing None means "use the unisolated default"."""
    return _current.set(broker)


def reset_broker(token) -> None:
    _current.reset(token)


def get_broker() -> SandboxBroker:
    broker = _current.get()
    if broker is not None:
        return broker
    global _default_local
    if _default_local is None:
        _default_local = SandboxBroker(policy=None, backend="local")
    return _default_local


def file_op(op: str, args: dict, cwd: str | None = None) -> SandboxResult:
    """Run one file operation through the currently bound broker."""
    return get_broker().execute(
        SandboxRequest(kind="file", cwd=cwd or os.getcwd(), op=op, args=args)
    )
