"""Landlock filesystem restrictions via raw syscalls (ctypes, no liblandlock).

A ruleset handles a set of access rights and grants them per path subtree.
Anything not granted is denied by the kernel on the resolved real path, so
symlinks and ``..`` cannot escape and the restriction is irreversible for the
process and its children.

Rights are versioned by ABI: using an access bit the running kernel does not
know makes ``landlock_create_ruleset`` fail with EINVAL, so the handled set is
computed from the ABI reported by the kernel.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446

LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
LANDLOCK_RULE_PATH_BENEATH = 1

# LANDLOCK_ACCESS_FS_* bits
EXECUTE = 1 << 0
WRITE_FILE = 1 << 1
READ_FILE = 1 << 2
READ_DIR = 1 << 3
REMOVE_DIR = 1 << 4
REMOVE_FILE = 1 << 5
MAKE_CHAR = 1 << 6
MAKE_DIR = 1 << 7
MAKE_REG = 1 << 8
MAKE_SOCK = 1 << 9
MAKE_FIFO = 1 << 10
MAKE_BLOCK = 1 << 11
MAKE_SYM = 1 << 12
REFER = 1 << 13  # ABI 2
TRUNCATE = 1 << 14  # ABI 3
IOCTL_DEV = 1 << 15  # ABI 5

# (bit, minimum ABI).  IOCTL_DEV is deliberately not handled: device ioctls
# are not part of our threat model and handling them tends to break tools.
_FS_RIGHTS: tuple[tuple[int, int], ...] = (
    (EXECUTE, 1),
    (WRITE_FILE, 1),
    (READ_FILE, 1),
    (READ_DIR, 1),
    (REMOVE_DIR, 1),
    (REMOVE_FILE, 1),
    (MAKE_CHAR, 1),
    (MAKE_DIR, 1),
    (MAKE_REG, 1),
    (MAKE_SOCK, 1),
    (MAKE_FIFO, 1),
    (MAKE_BLOCK, 1),
    (MAKE_SYM, 1),
    (REFER, 2),
    (TRUNCATE, 3),
)

_READ_ACCESS = EXECUTE | READ_FILE | READ_DIR
_WRITE_ACCESS = (
    WRITE_FILE | TRUNCATE | MAKE_REG | MAKE_DIR | MAKE_SYM
    | MAKE_FIFO | MAKE_SOCK | REMOVE_FILE | REMOVE_DIR | REFER
)
# rights that make sense on a non-directory rule (Landlock rejects dir-only
# rights on a file rule with EINVAL)
_FILE_RIGHTS = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE

O_PATH = getattr(os, "O_PATH", 0x200000)
O_CLOEXEC = getattr(os, "O_CLOEXEC", 0o2000000)


class _RulesetAttr(ctypes.Structure):
    # ABI >= 4 added handled_access_net, ABI >= 6 added scoped
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    ]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def abi_version() -> int:
    """Return the Landlock ABI version, or 0 when the kernel lacks Landlock."""
    libc = _libc()
    libc.syscall.restype = ctypes.c_long
    version = libc.syscall(
        ctypes.c_long(SYS_LANDLOCK_CREATE_RULESET),
        ctypes.c_void_p(0),
        ctypes.c_size_t(0),
        ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION),
    )
    if version < 0:
        return 0
    return int(version)


def _supported_fs_rights(abi: int) -> int:
    mask = 0
    for bit, min_abi in _FS_RIGHTS:
        if abi >= min_abi:
            mask |= bit
    return mask


def _ruleset_attr_size(abi: int) -> int:
    if abi >= 6:
        return 24
    if abi >= 4:
        return 16
    return 8


def _add_path_rule(
    libc,
    ruleset_fd: int,
    path: Path,
    access: int,
    handled: int,
) -> None:
    granted = access & handled
    if granted == 0:
        return
    try:
        st = os.stat(path)
    except OSError:
        return  # optional path (e.g. /lib64 on some distros) that exists nowhere
    is_dir = os.path.isdir(path)
    if not is_dir:
        granted &= _FILE_RIGHTS
        if granted == 0:
            return
    try:
        fd = os.open(path, O_PATH | O_CLOEXEC)
    except OSError:
        return
    try:
        attr = _PathBeneathAttr(granted, fd)
        rc = libc.syscall(
            ctypes.c_long(SYS_LANDLOCK_ADD_RULE),
            ctypes.c_long(ruleset_fd),
            ctypes.c_long(LANDLOCK_RULE_PATH_BENEATH),
            ctypes.c_void_p(ctypes.addressof(attr)),
            ctypes.c_uint32(0),
        )
        if rc != 0:
            err = ctypes.get_errno()
            # A path rule on something the kernel rejects is a policy bug:
            # fail closed instead of silently running with a narrower (or
            # wider, if add_rule failed before restrict_self) ruleset.
            raise OSError(err, f"landlock_add_rule({path}) failed: {os.strerror(err)}")
    finally:
        os.close(fd)


def restrict(read_paths, write_paths) -> int:
    """Apply read/write allowlists to the current process.  Returns the ABI
    version used.  Requires PR_SET_NO_NEW_PRIVS to have been set first."""
    abi = abi_version()
    if abi <= 0:
        raise RuntimeError("Landlock is not available on this kernel")
    handled = _supported_fs_rights(abi)

    libc = _libc()
    libc.syscall.restype = ctypes.c_long
    attr = _RulesetAttr(handled_access_fs=handled, handled_access_net=0, scoped=0)
    ruleset_fd = libc.syscall(
        ctypes.c_long(SYS_LANDLOCK_CREATE_RULESET),
        ctypes.c_void_p(ctypes.addressof(attr)),
        ctypes.c_size_t(_ruleset_attr_size(abi)),
        ctypes.c_uint32(0),
    )
    if ruleset_fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"landlock_create_ruleset failed: {os.strerror(err)}")
    try:
        # write rules also grant read/execute: you must be able to open a file
        # before you can modify it
        for path in write_paths:
            _add_path_rule(libc, ruleset_fd, Path(path), _READ_ACCESS | _WRITE_ACCESS, handled)
        for path in read_paths:
            _add_path_rule(libc, ruleset_fd, Path(path), _READ_ACCESS, handled)
        rc = libc.syscall(
            ctypes.c_long(SYS_LANDLOCK_RESTRICT_SELF),
            ctypes.c_long(ruleset_fd),
            ctypes.c_uint32(0),
        )
        if rc != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"landlock_restrict_self failed: {os.strerror(err)}")
    finally:
        os.close(ruleset_fd)
    return abi
