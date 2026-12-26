from pathlib import Path
import pytest

from nestom import memory, prompt, session, tools


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run every test in a throwaway workspace, with sessions, memory and input history saved in throwaway folders."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(tools, "WORKSPACE", workspace)
    monkeypatch.setattr(session, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path / "memory")
    monkeypatch.setattr(prompt, "HISTORY_FILE", tmp_path / "history")
    monkeypatch.chdir(workspace)
    return workspace
