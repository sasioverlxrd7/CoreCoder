"""Resource limits: cgroup v2 when the session delegates it, rlimit otherwise.

cgroup v2 gives reliable memory and process-count caps, but an unprivileged
desktop process can only create/attach cgroups inside a delegated subtree
(systemd's ``user@<uid>.service``).  If any step fails we fall back to
rlimits: RLIMIT_AS (only when no cgroup), CPU, FSIZE, NOFILE, CORE=0.
RLIMIT_NPROC is deliberately not used: it counts every process of the real
uid, so it would trip on the user's existing desktop processes.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

try:
    import resource
except ImportError:  # Windows: the sandbox launcher only runs on Linux
    resource = None

from .policy import ResourceLimits

CGROUP_ROOT = Path("/sys/fs/cgroup")


@dataclass
class CgroupHandle:
    path: Path
    memory: bool
    pids: bool

    def attach(self, pid: int) -> None:
        (self.path / "cgroup.procs").write_text(str(pid), encoding="ascii")

    def kill_all(self) -> None:
        try:
            (self.path / "cgroup.kill").write_text("1", encoding="ascii")
        except OSError:
            pass

    def cleanup(self) -> None:
        # kill stragglers first; rmdir only succeeds once the cgroup is empty
        self.kill_all()
        for _ in range(5):
            try:
                os.rmdir(self.path)
                return
            except FileNotFoundError:
                return
            except OSError:
                time.sleep(0.02)


def _current_cgroup_path() -> Path | None:
    try:
        text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            rel = parts[2].lstrip("/")
            return CGROUP_ROOT / rel if rel else CGROUP_ROOT
    return None


def _candidates() -> list[Path]:
    out: list[Path] = []
    uid = os.getuid()
    # systemd's per-user delegation root: normally empty of processes, owned
    # by the user, and has memory/cpu/pids controllers delegated to it
    out.append(CGROUP_ROOT / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service")
    current = _current_cgroup_path()
    if current is not None and current != CGROUP_ROOT and current not in out:
        out.append(current)
    return out


def _writable(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


class CgroupManager:
    """Best-effort cgroup v2 limits.  ``create()`` returns None when the
    environment cannot support it, and the child falls back to rlimits."""

    def __init__(self, root: Path | None = None):
        self._root = root

    def _pick_root(self) -> Path | None:
        if self._root is not None:
            return self._root if _writable(self._root) else None
        for candidate in _candidates():
            if not _writable(candidate):
                continue
            (self._enable_controllers(candidate))
            return candidate
        return None

    @staticmethod
    def _enable_controllers(path: Path) -> None:
        # no-internal-process rule: this fails on a cgroup that contains
        # processes, which is fine - the systemd delegation root is empty
        try:
            (path / "cgroup.subtree_control").write_text("+memory +pids", encoding="ascii")
        except OSError:
            pass

    def create(self, limits: ResourceLimits) -> CgroupHandle | None:
        if not limits.memory_mb and not limits.pids_max:
            return None
        root = self._pick_root()
        if root is None:
            return None
        name = f"corecoder-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        path = root / name
        try:
            path.mkdir(mode=0o700)
        except OSError:
            return None
        try:
            memory = limits.memory_mb is not None and (path / "memory.max").exists()
            pids = limits.pids_max is not None and (path / "pids.max").exists()
            if not memory and not pids:
                os.rmdir(path)
                return None
            if memory:
                (path / "memory.max").write_text(str(int(limits.memory_mb) * 1024 * 1024), encoding="ascii")
            if pids:
                (path / "pids.max").write_text(str(int(limits.pids_max)), encoding="ascii")
            return CgroupHandle(path=path, memory=memory, pids=pids)
        except OSError:
            try:
                os.rmdir(path)
            except OSError:
                pass
            return None


def apply_rlimits(limits: ResourceLimits, *, memory: bool = True) -> None:
    """Set per-process rlimits in the child.  ``memory=False`` when a cgroup
    already enforces memory.max (avoid RLIMIT_AS double-counting)."""
    if resource is None:
        raise RuntimeError("rlimit is not available on this platform")
    if limits.cpu_seconds:
        cpu = int(limits.cpu_seconds)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    if memory and limits.memory_mb:
        nbytes = int(limits.memory_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (nbytes, nbytes))
    if limits.fsize_mb:
        nbytes = int(limits.fsize_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (nbytes, nbytes))
    if limits.nofile:
        n = int(limits.nofile)
        resource.setrlimit(resource.RLIMIT_NOFILE, (n, n))
    # never leave core files behind
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def cgroup_available() -> bool:
    """Cheap check: is there a writable delegated cgroup root right now?"""
    for candidate in _candidates():
        if _writable(candidate):
            return True
    return False


def describe_cgroup_error() -> str | None:
    if cgroup_available():
        return None
    return "no writable delegated cgroup v2 subtree; using rlimits"
