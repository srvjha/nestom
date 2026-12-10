import json
from pathlib import Path

from openai.types.chat import ChatCompletionToolParam

WORKSPACE = Path.cwd().resolve()
MAX_CHARS = 50_000


# defining functions to used when a tool is called by model
def resolve_path(path: str) -> Path:
    full_path = (WORKSPACE / path).resolve()
    if not full_path.is_relative_to(WORKSPACE):
        raise ValueError(f"{path} is outside the workspace")
    return full_path


def list_files(path: str = ".") -> str:
    entries = sorted(resolve_path(path).iterdir())
    names = [f"{entry.name}/" if entry.is_dir() else entry.name for entry in entries]
    return "\n".join(names) or "(empty)"


def read_file(path: str) -> str:
    text = resolve_path(path).read_text(encoding="utf-8")
    if len(text) > MAX_CHARS:
        return f"{text[:MAX_CHARS]}\n[truncated: showing {MAX_CHARS} of {len(text)} characters]"
    return text


FUNCTIONS = {
    "list_files": list_files,
    "read_file": read_file,
}

TOOLS: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the files and folders in one folder. Folders end with /.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Folder path relative to the workspace. Defaults to the workspace root.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace.",
                    },
                },
                "required": ["path"],
            },
        },
    },
]


def run_tool(name: str, arguments: str) -> str:
    if name not in FUNCTIONS:
        return f"Error: unknown tool {name}"
    try:
        return FUNCTIONS[name](**json.loads(arguments or "{}"))
    except (OSError, ValueError, TypeError) as error:
        return f"Error: {error}"
