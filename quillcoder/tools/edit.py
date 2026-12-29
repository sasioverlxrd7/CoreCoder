"""Search-and-replace file editing (Claude Code's key innovation).

The core idea: instead of sending whole-file rewrites or line-number patches,
the LLM specifies an *exact* substring to find and its replacement. The
substring must appear exactly once in the file, which eliminates ambiguity
and makes edits safe and reviewable.

The actual read-modify-write happens inside the sandbox layer (see
quillcoder.sandbox.file_ops); this class keeps the trusted runtime side:
locking, undo checkpoints, and changed-file tracking for /diff.
"""

import base64
from pathlib import Path
from typing import ClassVar

from ..checkpoints import record_pair as _record_pair
from ..sandbox import file_op
from .base import Tool

# track files changed this session for /diff
_changed_files: set[str] = set()


class EditFileTool(Tool):
    name = "edit_file"
    mutating = True
    retry_safe = False
    reversible = True
    description = (
        "Edit a file by replacing an exact string match. "
        "old_string must appear exactly once in the file for safety. "
        "Include enough surrounding context to ensure uniqueness."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file to edit",
            },
            "old_string": {
                "type": "string",
                "description": "Exact text to find (must be unique in file)",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text",
            },
        },
        "required": ["file_path", "old_string", "new_string"],
    }

    def execute(self, file_path: str, old_string: str, new_string: str) -> str:
        from .base import FILE_MUTATION_LOCK

        try:
            with FILE_MUTATION_LOCK:
                p = Path(file_path).expanduser().resolve()
                prior = p.read_bytes() if p.exists() else None
                result = file_op("edit", {
                    "file_path": file_path,
                    "old_string": old_string,
                    "new_string": new_string,
                })
                if result.setup_error:
                    return f"Error: {result.setup_error}"
                if result.meta.get("ok"):
                    after_b64 = result.meta.get("after")
                    after = base64.b64decode(after_b64) if after_b64 else None
                    _record_pair(p, prior, after)
                    _changed_files.add(str(p))
                return result.stdout
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"
