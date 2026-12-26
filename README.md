# Custom Harness

sharing my learnings, built with AI help but i reviewed and understood every part (bs thoda bahut examples and formatting kr lunga)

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
8. **Context management** (`context.py`): when the chat gets too long, shorten the old part without losing the important details.
9. **Pinned facts** (`facts.py`): a list of important facts that my code keeps, so compacting doesn't lose them.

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
| `delegate_task` | hand a task to a sub-agent, see below | no, but the sub-agent's tools still ask |

File tools only work inside the folder you start it in. `run_command` can do anything your terminal can, so read the command before pressing `y`.

## Context management: rolling summary + pinned facts

The problem: we send the full chat on every call, so a long chat gets costly. Models also tend to miss things in the middle of a very long input, this is called **"lost in the middle"**.

The common ways to handle it:

| Approach | What it does | Problem |
|---|---|---|
| Sliding window | keeps only the latest messages, drops the old ones | old details are gone, even important ones |
| Summary only | turns old messages into a short summary | exact details like names, ports, paths can get lost |
| **Rolling summary + pinned facts** (what i use) | summary of the old part + a list of exact facts + latest messages as they are | costs one extra LLM call |

So after compacting, the LLM sees this:

```
system prompt
pinned facts       exact details: names, decisions, file paths, errors
rolling summary    short story of what happened so far
recent messages    word for word
```

- **Pinned facts**: my code keeps this list (`facts.py`), not the LLM. The LLM never rewrites the list, it can only ask for changes:
  - `ADD`: a new fact. It is permanent (name, preferences, decisions) or temporary (current bug, file being worked on)
  - `UPDATE 2`: same fact, new value. Example: `prefers Python (before: prefers TypeScript)`
  - `REMOVE 4`: the fact was wrong, or i said "forget it". It has to give a reason
- **Expiry**: a temporary fact that is not used in the last 5 compactions is removed automatically. I count compactions and not days, so going on a holiday doesn't delete anything.
- **Nothing is really lost**: removed facts are not sent to the LLM anymore, but they stay saved with the reason. `/facts` shows both lists.
- **Rolling**: next time it compacts, the old summary and the new messages become one new summary. So it keeps rolling forward with the chat.
- My limit is 250K tokens and it compacts at 200K, so there is some room left. The last ~20K tokens stay as they are.
- You can also do it yourself with `/compact`, and see the facts with `/facts`.
- The full chat is still saved on disk, only what we send to the LLM gets shorter.

It is not perfect. The LLM still decides what to add or remove, so it can miss a fact or sometimes remove a wrong one. That is why every change is shown when it compacts.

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

Inside the chat: `/tokens` shows where the tokens went, `/compact` shortens the chat, `/facts` shows the pinned facts, `/memory` shows what it remembers from earlier chats, `/remember` saves to memory now, `exit` quits.

Chats are saved as plain text in `~/.nestom/sessions/`, including any files it read.

## Streaming

Replies appear word by word as the model writes them, instead of all at once at the end. The model sends small chunks: bits of text, bits of tool calls and its thinking. Nestom prints the text right away and joins everything into one normal message for the chat history. If the connection drops halfway, it's an error instead of half a reply being saved as if it were complete.

## Prompt caching

Every call resends the whole chat, but the provider can reuse the part it has already seen. Those tokens are "cached" and cost about 20 times less. The token line shows them: `in 2,062 (1,152 cached)`.

Caching only works if every call goes to the same provider, and not every provider caches. I tested all of them for the default model: some cached nothing even though they list a cache price. So Nestom asks OpenRouter for three providers that cache well, cheapest first, and falls back to the others if they're down. In a 5-message test, that made the same chat 3 to 4 times cheaper.

## Sub-agents

Reading 6 files to answer one question fills the chat with all 6 files, and they get sent again on every call after that. So Nestom can hand a self-contained task to a helper, a sub-agent, with `delegate_task`.

- The sub-agent starts with a fresh, empty chat: its own short system prompt and the task. It can't see the main chat, so the task has to say everything it needs.
- It has the same tools and folder, except `delegate_task`, so it can't start sub-agents of its own.
- It runs its own loop (up to 20 steps) and sends back only its final answer. That answer is the only thing added to the main chat.
- Its tool calls show up indented, like `    [sub-agent] [read_file] {...}`, and anything that changes something still asks `allow? [y/N]`.
- Its messages aren't saved. Its tokens and cost still count in the totals.
- If it fails, the error goes back to the main agent as text so it can recover. Ctrl+C stops everything, like before.

It's the same loop as the main agent, just without saving or compacting.

## Memory across chats

Every chat used to start blank. Now, when a chat ends (`exit`, Ctrl+D or Ctrl+C at `you >`), Nestom makes one extra call and asks the model what is worth remembering for the next chats in the same folder. The next chat gets those memories in its system prompt.

- **Same rules as pinned facts.** The model can only send changes (`ADD`, `ADD TEMPORARY`, `UPDATE 2`, `REMOVE 4: reason`, `USED: 3`), and my code keeps the list. Removed memories stay saved with the reason.
- **Only what lasts.** Names, preferences, conventions, decisions and their reasons, facts about the project. Never the model's guesses, never a summary of the chat, and never anything about what it can or can't do. Old context like that once made Nestom refuse its own tools.
- **Temporary memories expire after 14 days without being used.** Here i count days, not compactions, because work from two weeks ago is usually done. Permanent memories never expire.
- If i didn't send a message, nothing is saved. If the save fails or the model replies in the wrong format, nothing changes. Ctrl+C while it saves skips it.
- `/memory` shows the memories and the removed ones, and `/remember` saves right away.
- Memories are plain JSON in `~/.nestom/memory/`, one file per folder.

## Tests

```
uv run pytest
```

They use a fake model, so they're fast, free and don't need an API key. They run in throwaway folders, so they never touch your files or saved chats. GitHub runs them on every push and pull request.

## License

MIT, see [LICENSE](LICENSE)
