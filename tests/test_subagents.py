import json
from pathlib import Path
from typing import Any

import pytest
from openai import OpenAIError
from openai.types.chat import ChatCompletionMessage

from nestom import agent as agent_module
from nestom.agent import HELPER_PROMPT, STOPPED_REASON, Agent
from nestom.session import Session
from fakes import FakeLLM, reply


def delegate(task: str) -> tuple[str, str]:
    return ("delegate_task", json.dumps({"task": task}))


def make_agent(workspace: Path, llm: FakeLLM, approve: Any = None) -> tuple[Agent, Session, list[tuple[str, str]]]:
    """An agent, its session, and the helper tool calls it shows."""
    session = Session.new(workspace)
    shown: list[tuple[str, str]] = []
    agent = Agent(
        llm,  # type: ignore[arg-type]
        session,
        on_tool_call=lambda name, args: None,
        approve=approve or (lambda name, args: True),
        on_notice=lambda text: None,
        on_text=lambda text: None,
        on_helper_tool_call=lambda name, args: shown.append((name, args)),
    )
    return agent, session, shown


class ToolsLLM(FakeLLM):
    """Also records the tool names sent with each request."""

    def __init__(self, *replies: ChatCompletionMessage) -> None:
        super().__init__(*replies)
        self.tool_names: list[set[str]] = []

    def chat(self, messages: list[Any], tools: list[Any], tool_choice: str = "auto", on_text: Any = None) -> ChatCompletionMessage:
        self.tool_names.append({tool["function"]["name"] for tool in tools})
        return super().chat(messages, tools, tool_choice, on_text)


def test_the_helper_answer_becomes_the_tool_result(isolated: Path) -> None:
    (isolated / "a.txt").write_text("hello")
    llm = FakeLLM(
        reply(None, delegate("What is in a.txt?")),
        reply(None, ("read_file", '{"path": "a.txt"}')),
        reply("a.txt says hello"),
        reply("The file says hello"),
    )
    agent, _, shown = make_agent(isolated, llm)
    assert agent.run("Check a.txt") == "The file says hello"
    assert shown == [("read_file", '{"path": "a.txt"}')]
    assert llm.requests[2][-1] == {"role": "tool", "tool_call_id": "call_read_file_0", "content": "hello"}
    assert llm.requests[3][-1] == {"role": "tool", "tool_call_id": "call_delegate_task_0", "content": "a.txt says hello"}


def test_the_helper_starts_fresh_without_delegate_task(isolated: Path) -> None:
    llm = ToolsLLM(reply(None, delegate("Find X")), reply("X is in b.py"), reply("Done"))
    agent, _, _ = make_agent(isolated, llm)
    agent.run("Where is X?")
    assert llm.requests[1] == [
        {"role": "system", "content": HELPER_PROMPT},
        {"role": "user", "content": "Find X"},
    ]
    assert "delegate_task" in llm.tool_names[0]
    assert "delegate_task" not in llm.tool_names[1]
    assert llm.tool_names[0] == llm.tool_names[2]


def test_only_the_delegate_call_and_answer_are_saved(isolated: Path) -> None:
    llm = FakeLLM(
        reply(None, delegate("List the files")),
        reply(None, ("list_files", "{}")),
        reply("The folder is empty"),
        reply("Nothing here"),
    )
    agent, session, _ = make_agent(isolated, llm)
    agent.run("What files are there?")
    saved = session.load()[0]
    assert saved == agent.messages[1:]
    assert [m["role"] for m in saved] == ["user", "assistant", "tool", "assistant"]
    assert saved[2]["content"] == "The folder is empty"
    assert len(list(session.path.parent.glob("*.jsonl"))) == 1


def test_a_helper_error_is_returned_and_the_agent_continues(isolated: Path) -> None:
    class FailingHelperLLM(FakeLLM):
        def chat(self, messages: list[Any], tools: list[Any], tool_choice: str = "auto", on_text: Any = None) -> ChatCompletionMessage:
            if messages[0]["content"] == HELPER_PROMPT:
                raise OpenAIError("API is down")
            return super().chat(messages, tools, tool_choice, on_text)

    llm = FailingHelperLLM(reply(None, delegate("Find X")), reply("The helper failed, sorry"))
    agent, _, _ = make_agent(isolated, llm)
    assert agent.run("Where is X?") == "The helper failed, sorry"
    assert "API is down" in llm.requests[-1][-1]["content"]


def test_helper_tools_ask_for_approval(isolated: Path) -> None:
    asked: list[str] = []

    def decline(name: str, args: dict) -> bool:
        asked.append(name)
        return False

    llm = FakeLLM(
        reply(None, delegate("Delete a.txt")),
        reply(None, ("delete_file", '{"path": "a.txt"}')),
        reply("The user said no"),
        reply("Not deleted"),
    )
    (isolated / "a.txt").write_text("keep me")
    agent, _, _ = make_agent(isolated, llm, approve=decline)
    agent.run("Delete a.txt")
    assert asked == ["delete_file"]
    assert (isolated / "a.txt").exists()


def test_ctrl_c_in_the_helper_stops_the_whole_task(isolated: Path) -> None:
    def interrupt(name: str, args: dict) -> bool:
        raise KeyboardInterrupt

    llm = FakeLLM(reply(None, delegate("Delete a.txt")), reply(None, ("delete_file", '{"path": "a.txt"}')))
    agent, session, _ = make_agent(isolated, llm, approve=interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.run("Delete a.txt")
    assert agent.messages[-2] == {"role": "tool", "tool_call_id": "call_delegate_task_0", "content": STOPPED_REASON}
    assert session.load()[0] == agent.messages[1:]


def test_a_helper_that_runs_out_of_steps_says_so(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module, "MAX_STEPS", 2)
    llm = FakeLLM(
        reply(None, delegate("Look around")),
        reply("Checking the root.", ("list_files", "{}")),
        reply(None, ("list_files", "{}")),
        reply("Gave up"),
    )
    agent, _, _ = make_agent(isolated, llm)
    agent.run("Look around")
    result = llm.requests[-1][-1]["content"]
    assert "stopped after 2 steps" in result and "Checking the root." in result


def test_helper_calls_dont_change_the_main_context_estimate(isolated: Path) -> None:
    class CountingLLM(FakeLLM):
        """Reports 1,000 input tokens for main calls, 50 for helper calls, and none for the last call."""

        def chat(self, messages: list[Any], tools: list[Any], tool_choice: str = "auto", on_text: Any = None) -> ChatCompletionMessage:
            message = super().chat(messages, tools, tool_choice, on_text)
            helper = messages[0]["content"] == HELPER_PROMPT
            self.last_input_tokens = 0 if not self.replies else 50 if helper else 1000
            return message

    llm = CountingLLM(reply(None, delegate("Find X")), reply("X is in b.py"), reply("Done"))
    agent, _, _ = make_agent(isolated, llm)
    agent.run("Where is X?")
    assert (agent.known_tokens, agent.known_count) == (1000, 2)


def test_tool_results_are_reported_apart_for_the_main_agent_and_the_helper(isolated: Path) -> None:
    (isolated / "a.txt").write_text("hello")
    llm = FakeLLM(
        reply(None, delegate("Read a.txt")),
        reply(None, ("read_file", '{"path": "a.txt"}')),
        reply("It says hello"),
        reply("Done"),
    )
    main: list[tuple[str, str]] = []
    helper: list[tuple[str, str]] = []
    agent = Agent(
        llm,  # type: ignore[arg-type]
        Session.new(isolated),
        on_tool_call=lambda name, args: None,
        approve=lambda name, args: True,
        on_notice=lambda text: None,
        on_text=lambda text: None,
        on_tool_result=lambda name, result: main.append((name, result)),
        on_helper_tool_result=lambda name, result: helper.append((name, result)),
    )
    agent.run("What is in a.txt?")
    assert helper == [("read_file", "hello")]
    assert main == [("delegate_task", "It says hello")]
