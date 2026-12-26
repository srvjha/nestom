import json
import os
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openai.types.chat import ChatCompletionToolParam

WORKSPACE = Path.cwd().resolve()
MAX_CHARS = 50_000
MAX_COMMAND_CHARS = 10_000
COMMAND_TIMEOUT = 120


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


def create_file(path: str, content: str = "") -> str:
    full_path = resolve_path(path)
    if full_path.exists():
        raise ValueError(f"{path} already exists")
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(content, encoding="utf-8", newline="")
    return f"Created {path}"


def write_file(path: str, content: str) -> str:
    full_path = resolve_path(path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(content, encoding="utf-8", newline="")
    return f"Wrote {path}"


def edit_file(path: str, old_text: str, new_text: str) -> str:
    full_path = resolve_path(path)
    text = full_path.read_text(encoding="utf-8", newline="")
    matches = text.count(old_text) if old_text else 0
    if matches != 1:
        raise ValueError(f"old_text must match exactly once in {path}, found {matches} matches")
    full_path.write_text(text.replace(old_text, new_text), encoding="utf-8", newline="")
    return f"Edited {path}"


def delete_file(path: str) -> str:
    full_path = resolve_path(path)
    if not full_path.exists():
        raise ValueError(f"{path} does not exist")
    full_path.unlink()
    return f"Deleted {path}"


def run_command(command: str) -> str:
    process = subprocess.Popen(
        command,
        shell=True,
        cwd=WORKSPACE,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,  # lets us stop the command and everything it started
    )
    try:
        output, _ = process.communicate(timeout=COMMAND_TIMEOUT)
        status = f"exit code {process.returncode}"
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        status = f"stopped after {COMMAND_TIMEOUT} seconds"
    except KeyboardInterrupt:
        os.killpg(process.pid, signal.SIGKILL)
        raise

    if len(output) > MAX_COMMAND_CHARS:
        output = f"[showing the last {MAX_COMMAND_CHARS} characters]\n{output[-MAX_COMMAND_CHARS:]}"
    return f"[{status}]\n{output or '(no output)'}"


FUNCTIONS: dict[str, Callable[..., str]] = {
    "list_files": list_files,
    "read_file": read_file,
    "create_file": create_file,
    "write_file": write_file,
    "edit_file": edit_file,
    "delete_file": delete_file,
    "run_command": run_command,
}
NEEDS_APPROVAL = {"create_file", "write_file", "edit_file", "delete_file", "run_command"}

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
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create a new file. Fails if the file already exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The file content. Defaults to an empty file.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Replace the whole content of a file. Use create_file for new files and edit_file for small changes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace.",
                    },
                    "content": {"type": "string", "description": "The full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one piece of text in a file. Read the file first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact text to replace. It must appear only once in the file.",
                    },
                    "new_text": {"type": "string", "description": "The replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file.",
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
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a shell command in the workspace and get its output and exit code. "
                f"It can't take input and is stopped after {COMMAND_TIMEOUT} seconds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to run."},
                },
                "required": ["command"],
            },
        },
    },
]
# The agent runs delegate_task itself, because the helper needs the model. Helpers get only TOOLS.
DELEGATE_TOOL: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "delegate_task",
        "description": (
            "Give a self-contained task to a helper agent and get back only its final answer. "
            "Use it for research or multi-step work whose details this chat doesn't need, "
            "for example reading several files to find where something is handled. "
            "The helper can't see this chat, so write the task with everything it needs: "
            "the goal, the files or names involved, and what its answer should contain."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "The full task for the helper."},
            },
            "required": ["task"],
        },
    },
}
MAIN_TOOLS = [*TOOLS, DELEGATE_TOOL]


def run_tool(name: str, arguments: str, approve: Callable[[str, dict[str, Any]], bool]) -> str:
    if name not in FUNCTIONS:
        return f"Error: unknown tool {name}"
    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        if name in NEEDS_APPROVAL and not approve(name, args):
            return "The user declined this action. Nothing was changed."
        return FUNCTIONS[name](**args)
    except (OSError, ValueError, TypeError) as error:
        return f"Error: {error}"
