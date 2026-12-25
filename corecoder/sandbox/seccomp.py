"""seccomp-bpf filter construction and installation, with no libseccomp.

The filter is a small hand-assembled classic-BPF program:

    load arch; reject anything that is not the native 64-bit ABI
    load nr;   reject the x32 syscall range
    for each denied syscall number: -> EPERM
    if network is off: socket(AF_UNIX) ok, every other domain -> EPERM
    otherwise -> ALLOW

seccomp can only inspect the syscall number, the arch and scalar argument
values - it cannot dereference pointers.  That is why filesystem policy lives
in Landlock and this module only narrows the syscall surface.
"""

from __future__ import annotations

import ctypes
import os
import platform

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

BPF_LD_W_ABS = 0x20
BPF_JMP_JEQ_K = 0x15
BPF_JMP_JGE_K = 0x35
BPF_RET_K = 0x06

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7

SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_KILL_PROCESS = 0x80000000

EPERM = 1
AF_UNIX = 1
X32_SYSCALL_BIT = 0x40000000

# seccomp_data offsets
OFF_NR = 0
OFF_ARCH = 4
OFF_ARGS = 16  # args[0] is at 16, each arg is 8 bytes

_SYSCALLS_X86_64: dict[str, int] = {
    "socket": 41,
    "ptrace": 101,
    "pivot_root": 155,
    "acct": 163,
    "mount": 165,
    "umount2": 166,
    "swapon": 167,
    "swapoff": 168,
    "reboot": 169,
    "sethostname": 170,
    "setdomainname": 171,
    "init_module": 175,
    "delete_module": 176,
    "kexec_load": 246,
    "add_key": 248,
    "request_key": 249,
    "keyctl": 250,
    "unshare": 272,
    "perf_event_open": 298,
    "open_by_handle_at": 304,
    "setns": 308,
    "process_vm_readv": 310,
    "process_vm_writev": 311,
    "finit_module": 313,
    "kexec_file_load": 320,
    "bpf": 321,
    "userfaultfd": 323,
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
}

_SYSCALLS_AARCH64: dict[str, int] = {
    "mount": 40,
    "umount2": 39,
    "pivot_root": 41,
    "acct": 89,
    "unshare": 97,
    "kexec_load": 104,
    "init_module": 105,
    "delete_module": 106,
    "ptrace": 117,
    "reboot": 142,
    "sethostname": 161,
    "setdomainname": 162,
    "socket": 198,
    "add_key": 217,
    "request_key": 218,
    "keyctl": 219,
    "swapon": 224,
    "swapoff": 225,
    "perf_event_open": 241,
    "open_by_handle_at": 265,
    "setns": 268,
    "process_vm_readv": 270,
    "process_vm_writev": 271,
    "finit_module": 273,
    "bpf": 280,
    "userfaultfd": 282,
    "kexec_file_load": 294,
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
}

_ARCHES: dict[str, tuple[int, dict[str, int]]] = {
    "x86_64": (AUDIT_ARCH_X86_64, _SYSCALLS_X86_64),
    "amd64": (AUDIT_ARCH_X86_64, _SYSCALLS_X86_64),
    "aarch64": (AUDIT_ARCH_AARCH64, _SYSCALLS_AARCH64),
    "arm64": (AUDIT_ARCH_AARCH64, _SYSCALLS_AARCH64),
}


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("len", ctypes.c_uint16),
        ("filter", ctypes.POINTER(_SockFilter)),
    ]


def arch_supported() -> bool:
    return platform.machine().lower() in _ARCHES


class _Assembler:
    """Tiny forward-only label assembler for classic BPF."""

    def __init__(self) -> None:
        self.ins: list[list[int]] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str | None, str | None]] = []

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"duplicate BPF label: {name}")
        self.labels[name] = len(self.ins)

    def emit(self, code: int, k: int) -> None:
        self.ins.append([code, 0, 0, k])

    def jmp(self, code: int, k: int, on_true: str | None = None, on_false: str | None = None) -> None:
        self.fixups.append((len(self.ins), on_true, on_false))
        self.ins.append([code, 0, 0, k])

    def resolve(self) -> list[list[int]]:
        for index, on_true, on_false in self.fixups:
            self.ins[index][1] = self._offset(index, on_true)
            self.ins[index][2] = self._offset(index, on_false)
        return self.ins

    def _offset(self, index: int, label: str | None) -> int:
        if label is None:
            return 0  # fall through
        target = self.labels[label]
        offset = target - index - 1
        if offset < 0:
            raise ValueError(f"backward jump to {label} is not supported")
        if offset > 255:
            raise ValueError(f"jump to {label} is too far for classic BPF")
        return offset


def build_filter(
    denied_syscalls: tuple[str, ...] | list[str],
    *,
    network_allowed: bool,
    machine: str | None = None,
) -> list[list[int]]:
    """Return the raw BPF instructions for one policy."""
    arch = (machine or platform.machine()).lower()
    if arch not in _ARCHES:
        raise ValueError(f"seccomp filter does not support architecture {arch!r}")
    expected_arch, table = _ARCHES[arch]

    numbers: list[int] = []
    for name in denied_syscalls:
        if name not in table:
            raise ValueError(f"unknown syscall in sandbox policy: {name!r}")
        numbers.append(table[name])

    asm = _Assembler()
    # architecture check: wrong ABI (e.g. i386 int 0x80) dies immediately
    asm.emit(BPF_LD_W_ABS, OFF_ARCH)
    asm.jmp(BPF_JMP_JEQ_K, expected_arch, on_true="nr", on_false="kill")
    asm.label("nr")
    asm.emit(BPF_LD_W_ABS, OFF_NR)
    # x32 syscalls share the x86_64 arch value but set bit 30
    asm.jmp(BPF_JMP_JGE_K, X32_SYSCALL_BIT, on_true="eperm", on_false="checks")
    asm.label("checks")
    for nr in numbers:
        asm.jmp(BPF_JMP_JEQ_K, nr, on_true="eperm")  # on_false falls through
    if not network_allowed:
        socket_nr = table["socket"]
        asm.jmp(BPF_JMP_JEQ_K, socket_nr, on_true="check_socket", on_false="allow")
        asm.label("check_socket")
        asm.emit(BPF_LD_W_ABS, OFF_ARGS)
        asm.jmp(BPF_JMP_JEQ_K, AF_UNIX, on_true="allow", on_false="eperm")
    asm.label("allow")
    asm.emit(BPF_RET_K, SECCOMP_RET_ALLOW)
    asm.label("eperm")
    asm.emit(BPF_RET_K, SECCOMP_RET_ERRNO | EPERM)
    asm.label("kill")
    asm.emit(BPF_RET_K, SECCOMP_RET_KILL_PROCESS)
    return asm.resolve()


def set_no_new_privs() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(
        ctypes.c_ulong(PR_SET_NO_NEW_PRIVS),
        ctypes.c_ulong(1),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
    ) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")


def install_filter(
    denied_syscalls: tuple[str, ...] | list[str],
    *,
    network_allowed: bool,
) -> None:
    """Install the seccomp filter on the current thread.  Irreversible and
    inherited across execve, so call it last, right before exec."""
    instructions = build_filter(denied_syscalls, network_allowed=network_allowed)
    array_type = _SockFilter * len(instructions)
    filters = array_type(*(_SockFilter(code, jt, jf, k) for code, jt, jf, k in instructions))
    prog = _SockFprog(len(instructions), filters)

    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    rc = libc.prctl(
        ctypes.c_ulong(PR_SET_SECCOMP),
        ctypes.c_ulong(SECCOMP_MODE_FILTER),
        ctypes.byref(prog),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_SECCOMP) failed: {os.strerror(err)}")
