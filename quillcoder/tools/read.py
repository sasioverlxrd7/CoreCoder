"""File reading with line numbers."""

from pathlib import Path
from typing import ClassVar

from ..sandbox import file_op
from .base import Tool


class ReadFileTool(Tool):
    name = "read_file"
    mutating = False
    retry_safe = True
    description = (
        "Read a file's contents with line numbers. "
        "Always read a file before editing it."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file",
            },
            "offset": {
                "type": "integer",
                "description": "Start line (1-based). Default 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Max lines to read. Default 2000.",
            },
        },
        "required": ["file_path"],
    }

    def execute(self, file_path: str, offset: int = 1, limit: int = 2000) -> str:
        try:
            result = file_op("read", {"file_path": file_path, "offset": offset, "limit": limit})
            if result.setup_error:
                return f"Error: {result.setup_error}"
            return result.stdout or "(empty file)"
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"
