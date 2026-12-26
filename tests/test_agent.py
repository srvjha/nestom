from pathlib import Path

import pytest
from openai import OpenAIError

from nestom import agent as agent_module
from nestom.agent import Agent, STOPPED_REASON
from nestom.session import Session
from fakes import FakeLLM, reply


def make_agent(workspace: Path, llm: FakeLLM, session: Session | None = None) -> Agent:
    return Agent(
        llm,  # type: ignore[arg-type]
        session or Session.new(workspace),
        on_tool_call=lambda name, args: None,
        approve=lambda name, args: True,
        on_notice=lambda text: None,
        on_text=lambda text: None,
    )


def test_runs_tools_until_the_model_answers(isolated: Path) -> None:
    (isolated / "a.txt").write_text("hello")
    llm = FakeLLM(reply(None, ("read_file", '{"path": "a.txt"}')), reply("It says hello"))
    agent = make_agent(isolated, llm)
    assert agent.run("What is in a.txt?") == "It says hello"
    assert llm.requests[1][-1] == {"role": "tool", "tool_call_id": "call_read_file_0", "content": "hello"}


def test_stops_after_max_steps(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module, "MAX_STEPS", 3)
    llm = FakeLLM(*[reply(None, ("list_files", "{}")) for _ in range(3)])
    assert make_agent(isolated, llm).run("loop forever") == "Stopped after 3 steps without finishing."


def test_a_failed_first_call_removes_the_question(isolated: Path) -> None:
    class DownLLM(FakeLLM):
        def chat(self, *args, **kwargs):
            raise OpenAIError("API is down")

    session = Session.new(isolated)
    agent = make_agent(isolated, DownLLM(), session)
    with pytest.raises(OpenAIError):
        agent.run("hi")
    assert len(agent.messages) == 1
    assert session.load()[0] == []


def test_ctrl_c_answers_open_tool_calls_and_is_saved(isolated: Path) -> None:
    def interrupt(name: str, args: dict) -> bool:
        raise KeyboardInterrupt

    llm = FakeLLM(reply(None, ("delete_file", '{"path": "a.txt"}')))
    session = Session.new(isolated)
    agent = make_agent(isolated, llm, session)
    agent.approve = interrupt
    with pytest.raises(KeyboardInterrupt):
        agent.run("delete a.txt")
    assert agent.messages[-2] == {"role": "tool", "tool_call_id": "call_delete_file_0", "content": STOPPED_REASON}
    assert agent.messages[-1].get("content") == "[I stopped this request before it finished.]"
    assert session.load()[0] == agent.messages[1:]


def test_compact_pins_facts_and_resumes_the_same(isolated: Path) -> None:
    llm = FakeLLM(*[reply(f"answer {n}") for n in range(4)], summary="# Facts\nADD: Name is Sam\n# Summary\nWe chatted.")
    agent = make_agent(isolated, llm)
    for n in range(4):
        agent.run(f"question {n} " + "x" * 4000)
    assert agent.compact(keep_tokens=0).startswith("Compacted")
    assert [fact.text for fact in agent.facts] == ["Name is Sam"]

    resumed = make_agent(isolated, FakeLLM(), agent.session)
    assert resumed.messages == agent.messages
    assert resumed.facts == agent.facts


def test_failed_compaction_changes_nothing(isolated: Path) -> None:
    llm = FakeLLM(*[reply(f"answer {n}") for n in range(3)], summary="not a summary")
    agent = make_agent(isolated, llm)
    for n in range(3):
        agent.run(f"question {n} " + "x" * 4000)
    before = list(agent.messages)
    assert agent.compact(keep_tokens=0).startswith("Compacting failed")
    assert agent.messages == before
