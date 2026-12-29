"""Sandbox launcher: the only place user-driven work enters a restricted process.

Started fresh by the broker as ``python -m quillcoder.sandbox.launcher``.  It
receives one JSON payload on stdin (request + serialized policy + whether the
broker already attached it to a cgroup), applies every restriction in order,
and then either ``execve``s the shell command (becoming the sandboxed process)
or runs one file operation and exits.

Setup is done in this fresh single-threaded process rather than in a
``preexec_fn`` of the multi-threaded runtime: forking a threaded process and
running Python before exec is unsafe.  Any failure before the target starts
is reported as a setup error and the broker surfaces it fail-closed.
"""

from __future__ import annotations

import json
import os
import sys

from . import file_ops, landlock, resources, seccomp
from .policy import SandboxPolicy

SETUP_ERROR_EXIT = 125
SETUP_ERROR_PREFIX = "[sandbox] "


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _fail(kind: str, error: BaseException) -> None:
    message = f"{SETUP_ERROR_PREFIX}setup error: {error}"
    if kind == "file":
        # file mode talks JSON on stdout; the broker unwraps setup_error
        _write_all(1, json.dumps({"setup_error": str(error)}).encode("utf-8"))
        os._exit(0)
    _write_all(2, (message + "\n").encode("utf-8", errors="replace"))
    os._exit(SETUP_ERROR_EXIT)


def _setup(policy: SandboxPolicy, cwd: str, cgroup_attached: bool) -> None:
    if cwd:
        os.chdir(cwd)
    # rlimits first; when a cgroup enforces memory.max skip RLIMIT_AS so the
    # two limits do not double-count
    resources.apply_rlimits(policy.resources, memory=not cgroup_attached)
    seccomp.set_no_new_privs()
    landlock.restrict(policy.read_paths, policy.write_paths)
    seccomp.install_filter(policy.denied_syscalls, network_allowed=policy.network)


def main() -> None:
    request_kind = "shell"
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        request = payload["request"]
        request_kind = request.get("kind", "shell")
        policy = SandboxPolicy.from_dict(payload["policy"])
        cgroup_attached = bool(payload.get("cgroup", False))
        _setup(policy, str(request.get("cwd", "")), cgroup_attached)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, SystemExit):
            raise
        _fail(request_kind, exc)

    if request_kind == "file":
        try:
            result = file_ops.dispatch(
                str(request["op"]),
                request.get("args") or {},
                str(request.get("cwd", "")),
            )
            _write_all(1, json.dumps(result).encode("utf-8"))
        except BaseException as exc:  # noqa: BLE001
            _write_all(1, json.dumps({"message": f"Error: {exc}", "meta": {"ok": False}}).encode("utf-8"))
        os._exit(0)

    command = str(request["command"])
    shell = "/bin/sh" if os.path.exists("/bin/sh") else "/bin/bash"
    try:
        os.execve(shell, ["sh", "-c", command], dict(os.environ))
    except BaseException as exc:  # noqa: BLE001
        _write_all(2, (f"{SETUP_ERROR_PREFIX}exec failed: {exc}\n").encode("utf-8", errors="replace"))
        os._exit(SETUP_ERROR_EXIT)


if __name__ == "__main__":
    main()
