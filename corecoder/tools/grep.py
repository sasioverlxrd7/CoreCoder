"""Content search with regex support."""

from typing import ClassVar

from ..sandbox import file_op
from .base import Tool


class GrepTool(Tool):
    name = "grep"
    mutating = False
    retry_safe = True
    description = (
        "Search file contents with regex. "
        "Returns matching lines with file path and line number."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search (default: cwd)",
            },
            "include": {
                "type": "string",
                "description": "Only search files matching this glob (e.g. '*.py')",
            },
        },
        "required": ["pattern"],
    }

    def execute(self, pattern: str, path: str = ".", include: str | None = None) -> str:
        try:
            result = file_op("grep", {"pattern": pattern, "path": path, "include": include})
            if result.setup_error:
                return f"Error: {result.setup_error}"
            return result.stdout
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"

    @staticmethod
    def _walk(root, include):
        from ..sandbox.file_ops import _walk as walk_impl

        return walk_impl(root, include)
