"""Sandbox policy objects.

One immutable ``SandboxPolicy`` travels from the runtime down to the launcher
child.  The built-in profiles are plain classmethods (code, not a config
format); ``to_dict`` / ``from_dict`` exist only because the launcher is a
separate process and the object has to cross the boundary.

Semantics are default-deny:
- filesystem: a path is accessible only if it is under a ``read_paths`` /
  ``write_paths`` entry.  Landlock has no "deny rule", so sensitive paths are
  protected by *not* being inside any allowed parent.
- network: ``network=False`` blocks AF_INET / AF_INET6 sockets in seccomp.
- syscalls: names in ``denied_syscalls`` return EPERM.
- resources: timeout in the broker, CPU/fsize/nofile/core in rlimits, memory
  and process count in cgroup v2 when the user session delegates it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Runtime + dynamic-loader paths every Linux command needs.  Kept deliberately
# narrow: note that neither /proc, /sys, /dev (as a directory) nor $HOME is in
# here, because /proc/<pid>/environ and ~/.ssh are readable by the same uid.
DEFAULT_READ_PATHS: tuple[str, ...] = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc",
)
DEVICE_READ_PATHS: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
    "/dev/urandom",
    "/dev/random",
)
# /dev/null and /dev/zero are harmless to write; without them `cmd > /dev/null`
# would fail under a read-only profile.
DEVICE_WRITE_PATHS: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
)

# Syscalls a normal build/test shell never needs and an attacker would.
# Every name here must exist in seccomp.SYSCALLS for both x86_64 and aarch64.
DEFAULT_DENIED_SYSCALLS: tuple[str, ...] = (
    "mount",
    "umount2",
    "pivot_root",
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
    "keyctl",
    "add_key",
    "request_key",
    "bpf",
    "perf_event_open",
    "userfaultfd",
    "init_module",
    "finit_module",
    "delete_module",
    "kexec_load",
    "kexec_file_load",
    "reboot",
    "swapon",
    "swapoff",
    "acct",
    "sethostname",
    "setdomainname",
    "unshare",
    "setns",
    "open_by_handle_at",
    # io_uring is a classic seccomp/LSM bypass surface; no dev tool needs it.
    "io_uring_setup",
    "io_uring_enter",
    "io_uring_register",
)

_SYSTEM_DIRS = ("/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/proc", "/sys", "/boot")


@dataclass(frozen=True)
class ResourceLimits:
    """Per-invocation limits.  ``timeout_s`` is enforced by the broker; the
    rest by the child (cgroup v2 where delegated, rlimit as fallback)."""

    timeout_s: int = 120
    cpu_seconds: int | None = 120
    memory_mb: int | None = 2048
    pids_max: int | None = 128
    nofile: int | None = 1024
    fsize_mb: int | None = 1024

    def to_dict(self) -> dict:
        return {
            "timeout_s": self.timeout_s,
            "cpu_seconds": self.cpu_seconds,
            "memory_mb": self.memory_mb,
            "pids_max": self.pids_max,
            "nofile": self.nofile,
            "fsize_mb": self.fsize_mb,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ResourceLimits:
        return cls(
            timeout_s=int(data.get("timeout_s", 120)),
            cpu_seconds=_opt_int(data.get("cpu_seconds")),
            memory_mb=_opt_int(data.get("memory_mb")),
            pids_max=_opt_int(data.get("pids_max")),
            nofile=_opt_int(data.get("nofile")),
            fsize_mb=_opt_int(data.get("fsize_mb")),
        )


def _opt_int(value) -> int | None:
    return None if value is None else int(value)


def _sensitive_paths() -> tuple[Path, ...]:
    home = Path.home()
    return (
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".config" / "corecoder",
        home / ".kube",
        home / ".docker",
    )


@dataclass(frozen=True)
class SandboxPolicy:
    name: str
    workspace: Path
    read_paths: tuple[Path, ...]
    write_paths: tuple[Path, ...]
    network: bool = False
    resources: ResourceLimits = field(default_factory=ResourceLimits)
    denied_syscalls: tuple[str, ...] = DEFAULT_DENIED_SYSCALLS

    # ---- built-in profiles ------------------------------------------------

    @classmethod
    def workspace_write(
        cls,
        workspace: Path | str,
        *,
        network: bool = False,
        resources: ResourceLimits | None = None,
        denied_syscalls: tuple[str, ...] | None = None,
        extra_read: tuple[Path | str, ...] = (),
        extra_write: tuple[Path | str, ...] = (),
    ) -> SandboxPolicy:
        ws = _norm(workspace)
        params: dict = {
            "name": "workspace-write",
            "workspace": ws,
            "read_paths": _dedupe([ws, *map(_norm, DEFAULT_READ_PATHS), *map(_norm, DEVICE_READ_PATHS), *map(_norm, extra_read)]),
            "write_paths": _dedupe([ws, *map(_norm, DEVICE_WRITE_PATHS), *map(_norm, extra_write)]),
            "network": network,
            "resources": resources or ResourceLimits(),
        }
        if denied_syscalls is not None:
            params["denied_syscalls"] = tuple(denied_syscalls)
        return cls(**params)._validated()

    @classmethod
    def read_only(
        cls,
        workspace: Path | str,
        *,
        network: bool = False,
        resources: ResourceLimits | None = None,
        denied_syscalls: tuple[str, ...] | None = None,
        extra_read: tuple[Path | str, ...] = (),
    ) -> SandboxPolicy:
        ws = _norm(workspace)
        params: dict = {
            "name": "read-only",
            "workspace": ws,
            "read_paths": _dedupe([ws, *map(_norm, DEFAULT_READ_PATHS), *map(_norm, DEVICE_READ_PATHS), *map(_norm, extra_read)]),
            "write_paths": _dedupe([*map(_norm, DEVICE_WRITE_PATHS)]),
            "network": network,
            "resources": resources or ResourceLimits(
                timeout_s=120, cpu_seconds=60, memory_mb=1024, pids_max=64, nofile=1024, fsize_mb=1024
            ),
        }
        if denied_syscalls is not None:
            params["denied_syscalls"] = tuple(denied_syscalls)
        return cls(**params)._validated()

    # ---- validation -------------------------------------------------------

    def _validated(self) -> SandboxPolicy:
        """Fail closed on a policy that would silently widen the boundary."""
        sensitive = _sensitive_paths()
        for kind, paths in (("read", self.read_paths), ("write", self.write_paths)):
            for path in paths:
                self._check_path(kind, path, sensitive)
        if not self.workspace.is_absolute():
            raise ValueError(f"sandbox workspace must be absolute: {self.workspace}")
        return self

    @staticmethod
    def _check_path(kind: str, path: Path, sensitive: tuple[Path, ...]) -> None:
        if not path.is_absolute():
            raise ValueError(f"sandbox {kind} path must be absolute: {path}")
        if path == Path("/"):
            raise ValueError("sandbox must not allow the filesystem root")
        # A rule on a directory covers its whole subtree, so allowing an
        # ancestor of a protected path would expose it (Landlock cannot
        # subtract).  Reject those here instead of discovering it at runtime.
        for secret in sensitive:
            if path == secret or path in secret.parents:
                raise ValueError(
                    f"sandbox {kind} path {path} would expose protected path {secret}"
                )
        if kind == "read":
            if path == Path("/proc") or Path("/proc") in path.parents:
                raise ValueError("sandbox must not allow /proc (environment leaks)")
            if path == Path("/sys") or Path("/sys") in path.parents:
                raise ValueError("sandbox must not allow /sys")
            if path == Path("/dev"):
                raise ValueError("allow individual device files under /dev, not the whole directory")
        else:
            for sysdir in _SYSTEM_DIRS:
                p = Path(sysdir)
                if path == p or p in path.parents:
                    raise ValueError(f"sandbox must not allow writing to {p}")

    # ---- transport --------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "workspace": str(self.workspace),
            "read_paths": [str(p) for p in self.read_paths],
            "write_paths": [str(p) for p in self.write_paths],
            "network": self.network,
            "resources": self.resources.to_dict(),
            "denied_syscalls": list(self.denied_syscalls),
        }

    @classmethod
    def from_dict(cls, data: dict) -> SandboxPolicy:
        if not isinstance(data, dict):
            raise ValueError("sandbox policy payload must be an object")
        policy = cls(
            name=str(data["name"]),
            workspace=_norm(data["workspace"]),
            read_paths=tuple(_norm(p) for p in data.get("read_paths", ())),
            write_paths=tuple(_norm(p) for p in data.get("write_paths", ())),
            network=bool(data.get("network", False)),
            resources=ResourceLimits.from_dict(data.get("resources", {})),
            denied_syscalls=tuple(str(s) for s in data.get("denied_syscalls", DEFAULT_DENIED_SYSCALLS)),
        )
        return policy._validated()


def _norm(path: Path | str) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _dedupe(paths: list[Path]) -> tuple[Path, ...]:
    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return tuple(out)
