# Custom Harness

sharing my learnings no ai will be used promise! (bs thoda bahut formatting kr lunga)

First command i used to init
uv init --python 3.13  (uv is project manager written in rust)


then i ran it

uv run custom-harness      


added fastapi
- uv add fastapi uvicorn   

---

# Nestom (new name of the project)

renamed it from custom-harness to nestom, so the run command is now `uv run nestom`

## What is a harness?

An LLM can only do one thing: take text and give text back. It can't open your files, run code or remember your last message.

A harness is the normal code we write around the LLM to give it those powers.

**Agent = LLM + Harness**

- LLM = the brain, decides what to do next
- Harness = the hands and memory, actually does it

## How it works (the loop)

This is the heart of the whole thing, it lives in `agent.py`

```
you ask something
      |
      v
send all messages + list of tools to the LLM  <---+
      |                                           |
      v                                           |
does the LLM want a tool?                         |
      |-- yes -> run the tool, add the result ----+
      |
      |-- no  -> show the answer, done
```

Example: "fix the bug in calc.py"

1. LLM asks to read `calc.py`, harness reads it and sends back the text
2. LLM asks to edit it, harness asks me first, then edits
3. LLM asks to run it, harness runs it and sends back the output
4. LLM sees it works and replies "fixed"

The LLM never touches the files itself. It only asks, our code does the work.

## How i built it, step by step

1. **Talk to the LLM** (`llm.py`): send messages, get a reply. Using a cheap Qwen model from OpenRouter.
2. **Chat in the terminal** (`cli.py`): take input, print the reply, repeat.
3. **Tools** (`tools.py`): normal Python functions, plus a description of each one so the LLM knows what it can ask for.
4. **The loop** (`agent.py`): connects the LLM and the tools.
5. **Approval**: before changing a file or running a command it asks `allow? [y/N]`.
6. **Token counter** (`tokens.py`): shows how many tokens go in and out, and the cost.
7. **Saved sessions** (`session.py`): chats are saved on disk so i can continue them later.

`server.py` is just my FastAPI practice, the agent doesn't use it.

## Tools it has

| Tool | What it does | Asks first? |
|---|---|---|
| `list_files` | see what is in a folder | no |
| `read_file` | read a file | no |
| `create_file` | make a new file | yes |
| `write_file` | replace a whole file | yes |
| `edit_file` | change one part of a file | yes |
| `delete_file` | delete a file | yes |
| `run_command` | run a terminal command | yes |

File tools only work inside the folder you start it in. `run_command` can do anything your terminal can, so read the command before pressing `y`.

## Things i learned

- **The LLM remembers nothing.** We send the full chat again on every call. That list of messages is the memory.
- **Just "hi" costs 700+ tokens**, because the system prompt and all the tool descriptions go with every call.
- **One question can be many LLM calls.** Every tool result goes back to the LLM so it can decide the next step.
- **Errors go back to the LLM as text**, so it can read them and try again instead of the app crashing.
- **Always put a limit on the loop** (20 steps here), or a confused LLM can keep going and burn money.

## Run it

You need [uv](https://docs.astral.sh/uv/) and an [OpenRouter](https://openrouter.ai) API key. Works on Mac and Linux.

```bash
export OPENROUTER_API_KEY=your_key

uv run nestom              # new chat
uv run nestom --continue   # open the last chat
uv run nestom --resume     # pick an old chat from a list
```

Inside the chat: `/tokens` shows where the tokens went, `exit` quits.

Chats are saved as plain text in `~/.nestom/sessions/`, including any files it read.

## Next

- context management: long chats get costly, so shorten old messages before sending
- streaming: show the reply while it is being written
- tests
