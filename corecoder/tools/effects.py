"""Write-ahead effect descriptions for file-mutating tools.

Before write_file / edit_file runs, the agent computes the hash of the file
before the call and the hash of the intended result. Both go into the
``tool_start`` event. If the process dies before the tool result is logged,
recovery compares the file on disk with those two hashes:

* current == target -> the write already took effect; synthesize success
* current == prior  -> the write never happened; safe to retry
* anything else     -> conflict; report unknown and never overwrite
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..sandbox.file_ops import compute_edit_bytes


def sha256_bytes(data: bytes | None) -> str | None:
    if data is None:
        return None
    return hashlib.sha256(data).hexdigest()


def args_digest(arguments: object) -> str:
    try:
        canonical = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        canonical = repr(arguments)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_effect(tool_name: str, arguments: dict | None) -> dict | None:
    """Return {path, prior_hash, target_hash} for write_file/edit_file."""
    if tool_name not in ("write_file", "edit_file") or not isinstance(arguments, dict):
        return None
    file_path = arguments.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        return None
    try:
        p = Path(file_path).expanduser().resolve()
        prior = p.read_bytes() if p.exists() else None
    except OSError:
        return None
    effect = {"path": str(p), "prior_hash": sha256_bytes(prior), "target_hash": None}
    if tool_name == "write_file":
        content = arguments.get("content")
        if not isinstance(content, str):
            return effect
        effect["target_hash"] = sha256_bytes(content.encode("utf-8"))
        return effect
    old_string = arguments.get("old_string")
    new_string = arguments.get("new_string")
    if not isinstance(old_string, str) or not isinstance(new_string, str) or prior is None:
        return effect
    new_bytes, _diff, error = compute_edit_bytes(
        prior, old_string, new_string, display_path=file_path, diff_path=str(p),
    )
    if error is None and new_bytes is not None:
        effect["target_hash"] = sha256_bytes(new_bytes)
    return effect


def classify_effect(effect: dict | None) -> tuple[str, Path | None]:
    """Compare disk state with a recorded effect: applied / retry / conflict / unknown."""
    if not isinstance(effect, dict):
        return "unknown", None
    path_str = effect.get("path")
    target_hash = effect.get("target_hash")
    prior_hash = effect.get("prior_hash")
    if not isinstance(path_str, str) or not isinstance(target_hash, str):
        return "unknown", None
    p = Path(path_str)
    try:
        current = p.read_bytes() if p.exists() else None
    except OSError:
        return "unknown", p
    current_hash = sha256_bytes(current)
    if current_hash == target_hash:
        return "applied", p
    if current_hash == prior_hash:
        return "retry", p
    return "conflict", p
