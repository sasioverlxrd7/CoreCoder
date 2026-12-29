"""File tool operations.

The same functions run in two places:
- inside the sandboxed launcher child (LinuxBackend), after Landlock has
  restricted the process to the policy's read/write paths;
- in the runtime process (LocalBackend, e.g. macOS/Windows or sandbox off).

Each returns ``{"message": str, "meta": dict}``.  ``message`` is the exact
text the tool historically returned; ``meta`` carries sideband data for the
trusted runtime (for edit_file: the bytes written, base64-encoded, so the
tool can keep its undo checkpoint without reading the file back).
"""

from __future__ import annotations

import base64
import difflib
import os
import re
import sys
import tempfile
from pathlib import Path

_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", "dist", "build"}


def _resolve(path: str, cwd: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path(cwd) / p
    return p.resolve()


def _ok(message: str, **meta) -> dict:
    return {"message": message, "meta": {"ok": True, **meta}}


def _err(message: str) -> dict:
    return {"message": message, "meta": {"ok": False}}


# ---- read_file -------------------------------------------------------------

def op_read(args: dict, cwd: str) -> dict:
    file_path = str(args["file_path"])
    offset = int(args.get("offset", 1))
    limit = int(args.get("limit", 2000))
    try:
        p = _resolve(file_path, cwd)
        if not p.exists():
            return _err(f"Error: {file_path} not found")
        if not p.is_file():
            return _err(f"Error: {file_path} is a directory, not a file")

        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)

        start = max(0, offset - 1)
        chunk = lines[start : start + limit]
        numbered = [f"{start + i + 1}\t{ln}" for i, ln in enumerate(chunk)]
        result = "\n".join(numbered)

        if total > start + limit:
            result += f"\n... ({total} lines total, showing {start+1}-{start+len(chunk)})"
        return _ok(result or "(empty file)")
    except Exception as e:  # noqa: BLE001
        return _err(f"Error: {e}")


# ---- write_file ------------------------------------------------------------

def _atomic_write_bytes(p: Path, data: bytes) -> None:
    """Write via temp file + fsync + rename so a crash never leaves a torn file."""
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def op_write(args: dict, cwd: str) -> dict:
    file_path = str(args["file_path"])
    content = str(args["content"])
    try:
        p = _resolve(file_path, cwd)
        _atomic_write_bytes(p, content.encode("utf-8"))
        n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return _ok(f"Wrote {n_lines} lines to {file_path}")
    except Exception as e:  # noqa: BLE001
        return _err(f"Error: {e}")


# ---- edit_file -------------------------------------------------------------

def compute_edit_bytes(
    raw: bytes, old_string: str, new_string: str, *, display_path: str, diff_path: str,
) -> tuple[bytes | None, str, str | None]:
    """Pure search-and-replace.

    Returns ``(new_bytes, diff, error)``. Shared by the sandboxed op and by the
    trusted runtime, which computes the intended target hash *before* the tool
    runs so an interrupted write can be classified from the file on disk.
    """
    try:
        raw_text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "", f"Error: {display_path} is not a UTF-8 text file (edit_file only edits text files)"
    # match on LF text, as read_file shows it, then write back the
    # file's most common line ending instead of the platform's
    crlf = raw_text.count("\r\n")
    counts = {"\n": raw_text.count("\n") - crlf, "\r\n": crlf, "\r": raw_text.count("\r") - crlf}
    eol = max(counts, key=counts.get) if any(counts.values()) else os.linesep
    content = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    old_norm = old_string.replace("\r\n", "\n")
    new_norm = new_string.replace("\r\n", "\n")
    occurrences = content.count(old_norm)

    if occurrences == 0:
        preview = content[:500] + ("..." if len(content) > 500 else "")
        return None, "", (
            f"Error: old_string not found in {display_path}.\n"
            f"File starts with:\n{preview}"
        )
    if occurrences > 1:
        return None, "", (
            f"Error: old_string appears {occurrences} times in {display_path}. "
            f"Include more surrounding lines to make it unique."
        )

    new_content = content.replace(old_norm, new_norm, 1)
    if "\n" in old_norm + new_norm:
        out = new_content.replace("\n", eol)
    else:  # one-line edit: every other byte stays as it was
        out = raw_text.replace(old_norm, new_norm, 1)
    diff = _unified_diff(content, new_content, diff_path)
    return out.encode("utf-8"), diff, None


def op_edit(args: dict, cwd: str) -> dict:
    file_path = str(args["file_path"])
    old_string = str(args["old_string"])
    new_string = str(args["new_string"])
    try:
        p = _resolve(file_path, cwd)
        if not p.exists():
            return _err(f"Error: {file_path} not found")
        try:
            raw = p.read_bytes()
        except OSError as e:
            return _err(f"Error: {e}")
        new_bytes, diff, error = compute_edit_bytes(
            raw, old_string, new_string, display_path=file_path, diff_path=str(p),
        )
        if error is not None or new_bytes is None:
            return _err(error or f"Error: could not edit {file_path}")
        _atomic_write_bytes(p, new_bytes)
        after_b64 = base64.b64encode(new_bytes).decode("ascii")
        return _ok(f"Edited {file_path}\n{diff}", path=str(p), after=after_b64)
    except Exception as e:  # noqa: BLE001
        return _err(f"Error: {e}")


def _unified_diff(old: str, new: str, filename: str, context: int = 3) -> str:
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines, new_lines,
        fromfile=f"a/{filename}", tofile=f"b/{filename}",
        n=context,
    )
    result = "".join(diff)
    if len(result) > 3000:
        result = result[:2500] + "\n... (diff truncated)\n"
    return result


# ---- glob -------------------------------------------------------------------

def op_glob(args: dict, cwd: str) -> dict:
    pattern = str(args["pattern"])
    path = str(args.get("path", "."))
    try:
        base = _resolve(path, cwd)
        if not base.exists():
            return _err(f"Error: {path} not found")
        if not base.is_dir():
            return _err(f"Error: {path} is not a directory")

        hits = list(base.glob(pattern))
        # sort by mtime, newest first
        hits.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)

        total = len(hits)
        shown = hits[:100]
        lines = [str(h) for h in shown]
        result = "\n".join(lines)

        if total > 100:
            result += f"\n... ({total} matches, showing first 100)"
        return _ok(result or "No files matched.")
    except Exception as e:  # noqa: BLE001
        return _err(f"Error: {e}")


# ---- grep -------------------------------------------------------------------

def op_grep(args: dict, cwd: str) -> dict:
    pattern = str(args["pattern"])
    path = str(args.get("path", "."))
    include = args.get("include")
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return _err(f"Invalid regex: {e}")

    base = _resolve(path, cwd)
    if not base.exists():
        return _err(f"Error: {path} not found")

    if base.is_file():
        files = [base]
        scan_truncated = False
    else:
        files, scan_truncated = _walk_for_search(base, include)

    scan_limit_msg = "... (5000 file scan limit reached; results may be incomplete)"
    matches = []
    for fp in files:
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                matches.append(f"{fp}:{lineno}: {line.rstrip()}")
                if len(matches) >= 200:
                    matches.append("... (200 match limit reached)")
                    if scan_truncated:
                        matches.append(scan_limit_msg)
                    return _ok("\n".join(matches))

    if matches:
        if scan_truncated:
            matches.append(scan_limit_msg)
        return _ok("\n".join(matches))
    if scan_truncated:
        return _ok(f"No matches found in scanned files.\n{scan_limit_msg}")
    return _ok("No matches found.")


def _walk_for_search(root: Path, include: str | None) -> tuple[list[Path], bool]:
    """Route through GrepTool._walk when the tool module is loaded in this
    process (the local backend), so existing tool-level patches still apply.
    Inside the sandboxed launcher the tool module is absent and the default
    walker runs."""
    tool_mod = sys.modules.get("quillcoder.tools.grep")
    if tool_mod is not None and hasattr(getattr(tool_mod, "GrepTool", None), "_walk"):
        return tool_mod.GrepTool._walk(root, include)
    return _walk(root, include)


def _walk(root: Path, include: str | None) -> tuple[list[Path], bool]:
    results = []
    truncated = False
    for item in root.rglob(include or "*"):
        if any(part in _SKIP_DIRS for part in item.relative_to(root).parts):
            continue
        if item.is_file():
            results.append(item)
        if len(results) >= 5000:
            truncated = True
            break
    return results, truncated


_OPS = {
    "read": op_read,
    "write": op_write,
    "edit": op_edit,
    "glob": op_glob,
    "grep": op_grep,
}


def dispatch(op: str, args: dict, cwd: str) -> dict:
    handler = _OPS.get(op)
    if handler is None:
        return _err(f"Error: unknown sandbox file op {op!r}")
    return handler(args, cwd)
