"""File pattern matching."""

from typing import ClassVar

from ..sandbox import file_op
from .base import Tool


class GlobTool(Tool):
    name = "glob"
    mutating = False
    retry_safe = True
    description = (
        "Find files matching a glob pattern. "
        "Supports ** for recursive matching (e.g. '**/*.py')."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern, e.g. '**/*.py' or 'src/**/*.ts'",
            },
            "path": {
                "type": "string",
                "description": "Directory to search in (default: cwd)",
            },
        },
        "required": ["pattern"],
    }

    def execute(self, pattern: str, path: str = ".") -> str:
        try:
            result = file_op("glob", {"pattern": pattern, "path": path})
            if result.setup_error:
                return f"Error: {result.setup_error}"
            return result.stdout
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"
