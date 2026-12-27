"""File creation / overwrite."""

from pathlib import Path
from typing import ClassVar

from ..checkpoints import record_pair as _record_pair
from ..sandbox import file_op
from .base import Tool
from .edit import _changed_files


class WriteFileTool(Tool):
    name = "write_file"
    mutating = True
    retry_safe = False
    reversible = True
    description = (
        "Create a new file or completely overwrite an existing one. "
        "For small edits to existing files, prefer edit_file instead."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path for the file",
            },
            "content": {
                "type": "string",
                "description": "Full file content to write",
            },
        },
        "required": ["file_path", "content"],
    }

    def execute(self, file_path: str, content: str) -> str:
        from .base import FILE_MUTATION_LOCK

        try:
            with FILE_MUTATION_LOCK:
                p = Path(file_path).expanduser().resolve()
                prior = p.read_bytes() if p.exists() else None
                result = file_op("write", {"file_path": file_path, "content": content})
                if result.setup_error:
                    return f"Error: {result.setup_error}"
                if result.meta.get("ok"):
                    _record_pair(p, prior, content.encode("utf-8"))
                    _changed_files.add(str(p))
                return result.stdout
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"
