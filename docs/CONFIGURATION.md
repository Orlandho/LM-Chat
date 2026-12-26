# Configuration

The Kit window and the CLI read the same settings file and the same
[environment variables](#environment-variables). The [MCP server for a USD file](MCP_SERVER.md#for-a-usd-file) reads
the same settings file too, but only its group `file_server`. Paths in this page are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/` unless they start with `scripts/` or
`tests/`.

## Providers

Three adapters (`providers/`) serve seven built-in profiles (`default_settings` in
`app/settings.py`). The CLI's `--provider` takes the name in the first column.

| `--provider` | Adapter | Default base URL | Key from |
|---|---|---|---|
| `lm_studio` (default) | OpenAI-compatible | `http://localhost:1234/v1` | none |
| `ollama` | OpenAI-compatible | `http://localhost:11434/v1` | none |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `anthropic` | Anthropic Messages | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` |
| `gemini` | Gemini API, native | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` |
| `gemini_openai` | OpenAI-compatible | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` |
| `nvidia` | OpenAI-compatible | `https://integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY` |

- The adapters use plain aiohttp, not the providers' SDKs. The native Gemini adapter sends
  the key only in the `x-goog-api-key` header.
- Reasoning that a provider needs back is replayed: Anthropic thinking blocks only after the
  last user message, and Gemini thought signatures (kept in `ToolCall.signature`, and on the
  native adapter in the exact part they came in).
- The adapters are tested against local HTTP servers that follow each provider's documented
  wire format (`tests/v2/providers/`). `scripts/smoke_gemini.py` runs a three-call live check
  of the Gemini adapter when a key is set: [last run](acceptance/gemini.md#the-adapter). LM Studio has been used
  [live](acceptance/cli-lm-studio.md). Other OpenAI-compatible servers use the same adapter but
  are untested.
- Redirects are not followed, so a key never reaches another host. The error names the status:
  correct the base URL.

**OpenAI models.** The Python adapter uses Chat Completions. This is what OpenAI documents
(read on 2026-12-22) and what the adapter does; it is tested against a scripted server only, and
no live OpenAI call has succeeded yet.

- From GPT-5.4 on, Chat Completions takes tools only with `reasoning_effort` set to `none`, and most
  current models default to `medium`. When `api.openai.com` refuses a request with tools (HTTP 400 or
  422), the adapter sends it once more with `none`. If that is accepted, it does so from the start
  for that model until the provider is created again. So these models use tools **without reasoning**.
  Documented examples: `gpt-6-luna`, `gpt-6-sol`, `gpt-5.6-terra`.
- Models that take tools only in the Responses API **do not work** with this adapter. Documented
  examples: GPT-6 Astra, GPT-6.1 Sol and Terra, GPT-6.2 Astra and Sol. The error shows the server's
  message; if the two refusals differ, it adds that the model may need that API. The
  [TypeScript agent](../ts/agent/README.md) uses the Responses API.
- Sources: [migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses),
  [reasoning](https://developers.openai.com/api/docs/guides/reasoning),
  [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna),
  [changelog](https://developers.openai.com/api/docs/changelog).

**When a request fails or an answer is cut off** (every provider):

- A rate limit, an overload or another temporary server error, before any output, is tried again
  at most twice. The wait is the one the server asks for, up to 60 s, or 2 s and 8 s. Ctrl-C or
  Stop ends it. A lost connection, a spend cap or an empty balance is not tried again
  (`agent/_retry.py`).
- If the output limit or a content filter of the provider ends an answer that has tool calls, none of
  them runs. The model is told what ended the answer and which call was cut, and the round counts as a
  repair. The broken arguments go back to the provider as empty ones; the saved chat keeps the original
  (`providers/_replay.py`). With Claude, a refusal or a full context window in the middle of a tool call
  ends the turn with an error instead.
- If the output limit, a content filter or the end of the model's context window cuts the final answer,
  a notice below it says which one. For the output limit it also says where to change it: **Longest answer**, on
  the tab Model of the settings, or `max_output_tokens` in the file. The saved chat keeps the reason (`cut_by`), so
  the notice is there again when you open it. Version 2.1 opens such a chat too, without the notice.
- An OpenAI-compatible server says the same for its output limit and for a full context window. When an
  answer ends that way, LM Chat asks the server for the context that the model has, and names the window
  if the tokens of the request and the answer reach it. LM Studio 0.4 or later tells it (`/api/v1/models`),
  and so does a server whose model list has it, like vLLM. If the server does not tell, or does not count
  tokens, the notice says output limit, as before.
- After an answer that filled the window, the next messages of that chat go with the earlier turns as the
  outline described below, and a notice says so. They go whole again when the server says that the model
  has more context than before, for example because you loaded it again in LM Studio. LM Chat forgets this
  when you close it or change the settings (`agent/_window.py`).
- **A long conversation is shortened before it is too long** (`agent/_budget.py`). Before each request, LM
  Chat estimates its tokens. Over the limit, older content is left out until the conversation takes half of
  its room: first the text of old tool results, from the oldest on, then the oldest turns but the last two,
  which go as the outline described below, and then the tool results of those two, which go as an outline
  too if the window has no room for the rest. What the model read in
  this turn stays, because a model that has to read the same again may never answer; if the server refuses
  the request, it goes in a shorter form, as described below. In the place of a result, a line tells the
  model what was left out: it can call a tool that only reads again, and it is told not to repeat an
  external call only to see its output. The next messages go on in the same form. A notice says what is left
  out the first time, and again when it is twice as much. The chat you see and the saved file stay complete.
- **The limit** is the context window of the model minus a quarter for the answer (at most 32,000 tokens),
  and 60,000 tokens at most, so that a chat does not cost more and more with a model that takes a million.
  LM Chat asks the server for the window, about once per message, less often if it does not tell, and only
  when the conversation is not short. Claude and Gemini tell it, and so do LM Studio, Ollama for a model
  that is loaded, and a server whose model list has it, like vLLM or OpenRouter. If nobody tells, it
  counts on 32,000 tokens, or 128,000 for `api.openai.com`, and on less once the server refused a shorter
  request. `context_window` in the [profile](#settings-file-and-keys) wins over all of that. Load a model
  again with more context, and the chat goes whole again.
- **What LM Chat itself takes.** Each request carries the descriptions of the tools and the instructions of LM Chat. In
  Omniverse, with Python on, that is about 11,500 characters, and 9,800 with Python off. It was about 5,500 before the
  tools for [scenes that move](#scenes-that-move-and-react). In tokens this is an estimate, because each model counts in
  its own way: about 3,000 for a local model such as Gemma, which had 3.7 characters for each token in the recorded
  evaluations, and more for Claude, which had 2.1. The summary of the scene, the conversation and the answer come on
  top of that. So load a local model with a context of 8,192 tokens or more. LM Studio loads one with 4,096 unless you
  choose more, and so can Ollama. That leaves about 1,000 tokens for all the rest.
- If thinking fills most of the window and no answer comes, the turn ends with an error that says so. The
  chat is not to blame, so it is neither sent again nor shortened.
- If a request does not fit the model's context window all the same, it is sent again with the earlier
  turns as a short outline: what you wrote, the final answers and the changes made, with long texts cut and
  the oldest turns left out. If that does not fit either, the outline gets shorter and long tool results of
  the current turn are cut, and at last the results of this turn that the model has seen are left out. A
  notice says so each time. The chat you see and the saved file stay complete (`agent/_conversation.py`).
  Some servers, like Ollama, do not refuse a conversation that is too long: they drop its oldest messages
  without a word. There, only the limit above helps, and it does not shorten what one turn reads. If the provider
  reports the full window as an error after the answer has started, the turn ends with that error and
  nothing is sent again.
  The next message then goes with the outline, or a later one if the provider starts to answer that
  one before it fails.
- If the model declines a turn, or a content filter of its provider stops the prompt or the answer
  before any text, the turn stays in the chat, with a notice, but it is not sent again: otherwise the
  model could decline your next messages too. If tools had already changed something in it, the model
  is told which tools ran, not what you wrote. If it keeps declining, start a new chat: an older turn
  can be the cause, for example in a chat that version 2.0.0 saved.
- If you stop a turn after it changed something, or may have, the turn stays in the chat, so the model
  knows about the change. If nothing had run, the turn leaves nothing. The same goes for closing LM Chat
  or Omniverse during a turn. When you open the chat again, a notice under the turn says that it did not
  finish. This needs Omniverse to close in order. If it crashes or is killed, what the running turn did is
  not in the saved chat. Whether Omniverse closes in order when the system stops it (SIGTERM on Linux) has
  not been checked yet.

**Cost with Claude.** The adapter caches the tools, the system prompt and the conversation, so each request
pays in full only for what is new (`providers/anthropic.py`). The cache lasts five minutes. A change of the
stage changes the system prompt, which holds a summary of the scene, so the next message writes the
conversation to the cache again. Writing costs a quarter more than sending without a cache. It is paid for
nothing if no other request comes in time, as when you wait longer after an answer that used no tools. A
server that refuses to cache the conversation, as Amazon Bedrock can, gets it without that mark. The CLI
and the window do not report cost.
`python scripts/measure_context.py` calculates it for long chats, with simulated answers. The
[evaluation harness](../evals/README.md#run-it) does, from the reported tokens and
[`prices.json`](../evals/prices.json), and stops at a cost cap.

## Environment variables

The window and the CLI read the same variables, so a server or a container needs no settings file
(`app/environment.py`). An empty or blank variable counts as not set.

| Variable | What it sets | CLI option |
|---|---|---|
| `LM_CHAT_SETTINGS_PATH` | The settings file, instead of `~/.omni_lm_chat/settings.json` | `--settings` |
| `LM_CHAT_PROVIDER` | The profile to use: one of the settings file, or a name of the table above. The aliases of `--provider` work too, such as `claude` | `--provider` |
| `LM_CHAT_BASE_URL` | The address of that profile's server, `http://` or `https://`, with its version path, such as `/v1` | none |
| `LM_CHAT_MODEL` | The model of that profile | `--model` |
| `LM_CHAT_APPROVAL_WITHOUT_WINDOW` | What is approved where there is [no window to ask in](#approvals-without-a-window): `deny-all` or `approve-writes` | The CLI ignores it, and has `--ask`, `--approve-writes` and `--deny-all` |
| `LM_CHAT_ACTIVITY_LOG` | [The record of what the agent did](#what-the-agent-did): `text`, `json` or `off` | `--activity-log` |
| `LM_CHAT_ACTIVITY_DETAIL` | `true` adds the texts of errors to that record | none |
| `LM_CHAT_STORAGE_PATH` | The folder of the saved chats, instead of `~/.lm_chat/sessions`. The CLI saves no chats, but it can [list, export and import](CLI.md) those | none |
| `OPENAI_API_KEY` and the others of the table above, or those in `api_key_env` | API keys | none |
| `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` | The [proxy](#proxy) for the connection to the model | none |

- **Order:** a CLI option wins, then the variable, then the settings file, then the built-in default.
  What a variable sets holds for that run and is never written to the settings file. Set the variables
  before you start Omniverse or the CLI: a running program does not see a later change. It does see one of the
  settings file: [when it counts](#changing-the-settings-while-lm-chat-is-open).
- **`LM_CHAT_BASE_URL` also says where the key goes.** The key of the profile is sent to that address,
  as a gateway needs. The CLI shows that server at the start, without the rest of the address, which can hold
  a key. A key [saved in the window](#api-keys) is the exception: it only goes to the server that it was saved
  for. In a user or a password, write `@`, `/`, `?` and `#` as `%40`, `%2F`, `%3F` and `%23`. After the
  host, write `@` as `%40`. For your own OpenAI-compatible server, `LM_CHAT_PROVIDER=lm_studio` sends no key, and
  `LM_CHAT_PROVIDER=openai` sends `OPENAI_API_KEY`.
- **With another `--provider`,** `LM_CHAT_BASE_URL` and `LM_CHAT_MODEL` are not used, and a warning
  says so: they belong to the provider of the variables or of the settings file, and one provider's
  key must not go to the server of another.
- An unknown provider or an address that is not valid is an error: the CLI exits with 2, and the window
  says "Not connected" with the reason. If the file of `LM_CHAT_SETTINGS_PATH` does not exist, the built-in
  settings are used, with a warning. A value of `LM_CHAT_APPROVAL_WITHOUT_WINDOW` that is not valid is
  `deny-all`, with a warning. One of `LM_CHAT_ACTIVITY_LOG` is the default, and one of
  `LM_CHAT_ACTIVITY_DETAIL` is `false`, with a warning too.

In a container:

```bash
export LM_CHAT_PROVIDER=openai LM_CHAT_BASE_URL=http://vllm:8000/v1 LM_CHAT_MODEL="<model id>"
export OPENAI_API_KEY="<key of that server>"
python -m orlandodorival.lm_chat.cli --stage scene.usda --prompt "How many lights are there?"
```

**With no home folder,** as for a container's user that has no `HOME` and that the system does not
know, both work with the built-in settings and a warning, unless `LM_CHAT_SETTINGS_PATH` names a file.
Chats are not saved unless `LM_CHAT_STORAGE_PATH` names a folder; the window says so, and keeps them in
memory. Only a path that starts with `~` is an error then: write it in full. The CLI and the MCP
server also run on a read-only disk; only saving needs one that can be written.

### Proxy

The connection to the model goes through the proxy that the environment names (`providers/_proxy.py`):
`HTTP_PROXY` for `http://` servers and `HTTPS_PROXY` for `https://` ones. The names work in lower case
too, and lower case wins.

- **A server on this machine never uses it:** `localhost`, `127.0.0.0/8`, `::1` and `0.0.0.0`. A server in
  your own network does, unless `NO_PROXY` names it.
- `NO_PROXY` is a list with commas or spaces: a name such as `corp.example`, which covers its subdomains
  too, a `host:port`, an address, a network such as `10.0.0.0/8`, or `*` for every server.
- The proxy is an `http://` or `https://` one, such as `http://user:password@proxy.example:3128`. In the user
  and the password, write characters such as `@`, `/` and `#` as `%40`, `%2F` and `%23`. SOCKS proxies
  are not supported: the error says so.
- `ALL_PROXY`, the proxy settings of Windows and macOS, and `~/.netrc` are not read.
- MCP servers do not get these variables. Put them in the server's own `env` if it needs them.

## The settings panel

From 2.2 on, the gear at the top of the LM Chat window opens the settings, in the same window. The name of the model,
next to it, opens them at the tab **Model**. **< Back** and the gear go back to the chat, which is as you left it. The
settings are those of the [settings file](#settings-file-and-keys), so a change there holds for the window, the CLI and
the MCP servers, and a change of the file shows in the panel. Everything that the CLI and the MCP servers can be told is
there, except [what belongs to one run](#not-in-the-panel). The logic is in `app/settings_panel.py`, and the drawing in
`kit/settings.py`.

- **Nothing is written until you press Apply.** Then only what you changed is written. **Discard** forgets it, and going
  back to the chat keeps it for later, except a key or the value of a variable of an MCP server. A value that is not
  valid is not saved: a line below it says what is valid.
- **If the model asks for an approval meanwhile,** the window goes to the chat, because the question is there. What you
  typed is still in the settings when you come back, also a key. The token of the open stage is hidden again.
- **If another program changed the same setting meanwhile,** nothing is written. The panel shows the new value, and
  says what you had. If the list of the MCP servers changed after you turned them on, they are off again until you look. If the
  file cannot be written, what you typed is still there.
- **What takes protection away asks for a second click,** and says the risk first: changes without asking, Python if it was
  off, what is approved with no window, changes by the MCP server for a file, and each MCP server that is new, has
  another command or is turned on. The other way takes one click.
- **A [variable](#environment-variables) that wins over a setting** is told next to it. The panel shows what the file
  has, and never writes the value of a variable.
- **Restore this tab** brings back how LM Chat comes, after a second click. Your keys, your chats, the providers that
  you added and your MCP servers stay. On **Permissions**, that turns [Python](#turn-python-off-or-on) on. You still have
  to press Apply.
- What you apply counts at once in this window, or from your next message while an answer runs. A choice of **Permissions**
  that asks you about the changes or refuses them, and Python off, count in that answer too: the next change asks, or is
  refused, and a question that is open goes away if its call is refused now. The panel says so when you press Apply. Other
  programs of LM Chat that are open notice what you apply,
  [with their own rules](#changing-the-settings-while-lm-chat-is-open): what allows more waits there until they start again. **Let another AI connect** and its port count at once in the Omniverse where you
  change them. If another Omniverse changed that switch, **Turn it on here** or **Turn it off here** does the same in
  this one.
- **What the file allows and this window does not use yet** has a line, "Not in this window yet", below its setting, with
  the button **Use it here now**. It asks for the second click too when it takes protection away. **Keep my chats** has
  the line without the button: it counts from the next start. The setting shows what the file has, so for the changes of
  the stage the options also say which one this window still uses.
- In a narrow window the tabs take two lines. The panel reads the file when you open it, and again before it writes.

| Tab | What it has |
|---|---|
| Model | The provider in use, with **Add** and **Remove**, its address, its model and its key. **Test** and **Find models**. [What LM Studio has in its memory](#the-memory-of-lm-studio), and **Free memory**. Temperature, the longest answer and the context window. The name of the provider, the protocol, the variable with the key and two time limits |
| Permissions | What happens [when the AI wants to change the stage](#stage-changes-without-asking), [Python](#python-code-in-kit), and what is approved [with no window open](#approvals-without-a-window) |
| MCP | The MCP servers that LM Chat uses: which of them run, on or off, add, change and remove, and one switch for all of them. [Other AIs on the open stage](MCP_SERVER.md#for-the-stage-open-in-omniverse): the switch, the port, how it is doing, the token and the lines to paste. [Other AIs on a saved file](MCP_SERVER.md#for-a-usd-file): whether they can change it, whether it is saved at the end, and the lines to paste |
| Limits | The limits of a turn (`budgets`), and how long an MCP server can take to start |
| General | [Saved chats](#saved-chats-in-the-kit-window), [the record of what the agent did](#what-the-agent-did), where the settings file is, and what is wrong in it |

**Providers**

- The provider that you choose in the list is the one in use after Apply. The one in use cannot be removed: choose
  another one first. Nor can the one that `LM_CHAT_PROVIDER` names.
- A cloud service of the built-in list keeps its address. If you type the address of another server there, Apply saves a
  new provider, such as `OpenAI (gw.example)`, and puts it in use. The key and the variable of the usual one do not
  go with it. The address of LM Studio and of Ollama changes in place.
- **Save key** and **Remove key** act at once. The panel never shows a key again, and forgets one that you typed and did
  not save when you choose another provider, go back to the chat or close the window. [Where a key is](#api-keys).
- **Test** and **Find models** ask the server for its list of models, so they cost nothing. If the list says that the
  server is LM Studio, they also ask it what it has in its memory. They ask for nothing else. They use
  the address and the key on the screen, also before you save them. The button names the server. The answer says which
  of these it is: nobody answers, the key is refused, the model is not in the list, the server gives no list (it may
  still work), or everything is right.

**MCP servers**

- Before a new command, or a changed one, is taken, you see the whole line that will run. When you turn a server on you see
  its line again, and those of all of them when you turn on **Use MCP servers**: another program can have changed them.
- The values of variables are not shown, not even the old ones: type a new value to replace one. Arguments are shown, so
  put a key into a variable and not into an argument.

### The memory of LM Studio

A model takes much of the memory of the graphics card, which the scene needs too. On the tab Model:

- **See what is loaded** asks LM Studio which models it has in its memory. The button is there when the provider is at
  the usual address of LM Studio, `localhost:1234`. At another address the row comes after **Test** or **Find
  models**, if the server says that it is LM Studio. Other servers have no such row and are not asked.
- **Load the model with a context of 8,192 tokens or more,** in LM Studio itself. With 4,096, which it uses unless you
  choose more, the tools of LM Chat take most of it ([how much](#providers)).
- **Free memory**, next to each model, takes it out of the memory after a second click. Another program could be using
  it. LM Studio loads it again when a message needs it, which can take a while, unless you turned off there that
  models load by themselves.
- It needs LM Studio 0.4.0 or later (`GET /api/v1/models` and `POST /api/v1/models/unload` of
  [its own API](https://lmstudio.ai/docs/developer/rest)). The panel says so if yours is older.
- What was loaded is as of the last click. The panel forgets it when you go back to the chat.

### Not in the panel

The scene to open, the question, where to save and `--json` are of one run of the [CLI](CLI.md) or of
[`lmchat-mcp`](MCP_SERVER.md). The Kit settings `window`, `connectOnStartup` and `saveHistory` are of one start of
Omniverse. `LM_CHAT_SETTINGS_PATH` and `LM_CHAT_STORAGE_PATH` say where the files are.

## Settings file and keys

- At startup, and [before each message if it changed](#changing-the-settings-while-lm-chat-is-open), LM Chat reads
  `~/.omni_lm_chat/settings.json`, or the file that `LM_CHAT_SETTINGS_PATH` names
  (`default_settings_path` in `app/settings.py`). By default it is
  the same file v1 used. A v2 file looks like this (the module docstring of `app/settings.py` has the full schema):

  ```json
  {"schema_version": 2,
   "active_profile": "LM Studio",
   "profiles": [{"name": "LM Studio", "kind": "openai_compat",
                 "base_url": "http://localhost:1234/v1", "default_model": ""}],
   "mcp_servers": [{"name": "files", "command": "my-mcp-server", "args": [], "enabled": true}],
   "budgets": {"max_tool_rounds": 8, "max_repairs": 2, "approval_timeout_s": null},
   "live_server": {"enabled": false, "port": 28411},
   "allow_python": true,
   "approval_without_window": "deny-all",
   "activity_log": null,
   "activity_detail": false}
  ```

  A v1 file is read too. A missing file gives built-in defaults with LM Studio active.
  Fields that you leave out keep their defaults, so the file can hold only what you change. `profiles` is one of
  them: if you write it, it replaces the whole built-in list. To keep that list and change something in it, use
  `profile_changes` ([below](#fields-from-22-on)).
  Invalid entries are skipped with a warning that names the entry, never a value.
  `mcp_servers` is a list. In each server, `args` holds only strings, `env` has only string
  values (`"8080"`, not `8080`), and `enabled` is `true` or `false` without quotes. A server
  that breaks one of these rules is not started.
- `live_server` is the MCP server for the stage open in Omniverse, for other AIs
  ([what it is](MCP_SERVER.md#for-the-stage-open-in-omniverse)). **Let another AI connect**, in
  [the panel](#the-settings-panel), writes `enabled`; only the JSON value `true` turns it on. `port` is a number from
  1024 to 65535. The panel uses another one at once; if you change it here, turn that switch off and on, with **Apply**
  each time. With `0`, the system gives a free port, another one at each start, so clients lose the address. The CLI
  ignores it. Its token is in a file of its own, `live_server_token.json`, in the same folder, written like the settings
  file. To replace it, press **New token** in the tab **MCP** of the panel.
- Each MCP server has 60 s in total to start and list its tools (`tools/mcp.py`), or the seconds of
  [`mcp_start_timeout_s`](#fields-from-22-on). One that does
  not is stopped and skipped, with a message, and the others still work. LM Chat goes on trying to
  start it in the background, first after 5 s and then less and less often, up to once every 5 minutes.
  When it runs, the model has its tools from the next message on.
- From 2.2 on, a server that is slow to start, such as an `npx` that has to download something, does not hold back
  the others. The window, and the CLI when you type in a terminal, wait at most 8 s for the servers that are not ready
  (`MCP_GRACE_S` in `app/compose.py`), and less if all are ready before. The chat then starts with the tools that
  there are. The status of the window says which servers are still starting, and so does a line of the CLI. That is no
  error: each one goes on, with its 60 s counted from its start, and the model has its tools from your first message
  after it is ready. There is [a card](#when-something-goes-wrong), or a warning in the CLI, only if it fails or that
  time is over. LM Chat waits for all of them, as before, with [`--prompt`](CLI.md), when the input of the CLI is no
  terminal, and in Omniverse [without a window](#without-a-window): there the first message can be the only one.
- Each try runs the server's `command` again. A server that runs but does not answer in that time is
  started 3 times in a row at most, because it may open a page to sign in each time (`npx mcp-remote`
  does). A warning then says so. Finish the sign-in, run the command once in a terminal if it has
  something to download, or raise `mcp_start_timeout_s` if it is only slow. Then turn the LM Chat extension off
  and on, or restart the command line.
- An MCP server that goes down later is started again when one of its tools is called next, up to 3
  times in 10 minutes. The call that was running when it went down fails and is not sent again,
  because it may have done its work.
- API keys: from the environment, from the keys saved in the window or from `api_key` of the profile
  ([the order, and where they are](#api-keys)). An empty key sends no auth header.
- With no `default_model`, the first model the provider lists is used
  (`choose_model` in `app/compose.py`).
- `request_timeout_s` in a profile, 120 by default, is how many seconds LM Chat waits for each new piece of an
  answer. `connect_timeout_s`, 10 by default, is for reaching the server. A value that is not a number above 0
  counts as the default, with a warning.
- `budgets` holds the limits of a turn. If one of its values is not valid, all of them go back to their defaults,
  with a warning in the log:

  | Field | Default | What it limits |
  |---|---|---|
  | `max_tool_rounds` | 8 | Answers of the model that ask for tools |
  | `max_repairs` | 2 | Those answers with a call that is not valid |
  | `max_calls_per_round` | 8 | Calls that run from one answer |
  | `tool_timeout_s` | 120 | Seconds for a call to an MCP server, 600 at most. Also for `play_scene` in Omniverse, which ends by itself after 90 at most |
  | `approval_timeout_s` | `null`, no limit | [Seconds to answer a request for approval](#approvals-without-a-window) |

  [What happens at each limit](SECURITY_MODEL.md#budgets-and-limits).
- `context_window` in a profile, a whole number like `32768`, says how many tokens a request and its answer
  can have together. Set it when the server does not tell it, or to keep requests shorter. It belongs to the
  profile, so change it when you use another model there. A value above the real window makes long chats
  cost a refused request again.
- Settings and history files have mode `0o600` in a `0o700` directory (`app/_files.py`; best
  effort on Windows), and a write that stops half-way leaves what was there before. Chat
  sessions go to `~/.lm_chat/sessions`, or `$LM_CHAT_STORAGE_PATH` when set, in the files that
  [Saved chats in the Kit window](#saved-chats-in-the-kit-window) describes. They
  hold messages only, never API keys or headers. If a chat cannot be saved after a turn, the
  turn stays as it ended and a notice says why. A session file that is not valid JSON
  (v1 files too), or a file of 2.0 or later that is not a valid session, is moved unchanged to
  `quarantine/` in that folder, and the window names it. If LM Chat did not give the file its name, the file
  stays where it is. [Other programs can have files in that folder](#saved-chats-in-the-kit-window). Set
  `/exts/orlandodorival.lm_chat/saveHistory` to false, or [`save_history`](#fields-from-22-on) in the settings
  file, to keep chats in memory only. Chats are saved only if both say so. The files that are there stay.
- `repr` hides secrets: `ProviderConfig` leaves out `api_key` and `extra_headers`, and
  `McpServerConfig` shows only how many `args` and `env` entries it has. Provider error
  text is redacted (`providers/_http.py`).
- The Kit setting `/exts/orlandodorival.lm_chat/connectOnStartup` (default `true`) builds
  the agent at startup, and starts the MCP server for the open stage if its switch is on. With `false`, neither
  starts by itself. The Kit tests turn it off.
- You can change the settings in [the window](#the-settings-panel) or edit the file:
  [when a change of the file counts](#changing-the-settings-while-lm-chat-is-open).
- When LM Chat changes the settings file, it writes only the fields that change. Everything else stays: fields that
  it does not know, entries that it could not read and the order. A file that is not valid JSON is left as it is, and
  the error names the line and the column. So is a file that has a field twice with different values, such as a second
  `mcp_servers`, because only one of them could stay: the error names the field. If the settings file is a link, the
  file that it leads to is written, and the link stays.
- Two programs of LM Chat that change the settings file at the same time wait for each other, with a lock file next
  to it, `.settings.json.lock`. It is there only for that moment; on Windows it stays, empty. After half a second,
  the change is not made, and you can try again. On a disk without locks, such as some network drives, there is no
  wait, and the log says so.
- A v1 file stays as it is until a profile or the active profile changes. Then it gets `active_profile` and
  `profiles` too, which count from then on, and its old fields stay for a program that still uses version 1. If a
  key is taken out of a profile, it goes from the old fields too.
- If the provider cannot be reached at startup (for example, LM Studio is not running), the
  Kit window opens and its status reads "Not connected: …" with the reason, or with a pointer
  to the Kit log for an unexpected error. [A card](#when-something-goes-wrong) in the chat says what to do. The CLI
  prints the reason and exits with 1. If the profile has a `default_model`, the CLI does not ask the server
  first, so the first message shows the error.
- From 2.2 on, "Ready" in Kit means that the server answered, also with a `default_model`. LM Chat asks it for its
  list of models, with your key and nothing of the chat, and waits 5 s at most. Until then the status is
  "Connecting...", and you can send a message already. A server that has no such list, or refuses it, did answer,
  so it counts as ready. The next message then shows whether your key and model are right.
- In Kit you do not have to connect again when you start the model later. LM Chat keeps trying by itself,
  after 2 s and then less and less often, up to once a minute. It does so when the server does not answer or,
  with no `default_model`, is busy or lists no model, and the status says it. To go on at once, send your message:
  LM Chat tries right then. If it cannot reach the server, the text goes back to the prompt. With a
  `default_model`, the message stays in the chat, and "Try again" sends it again.
- What waiting cannot change is not tried again: a key that the server rejects, an address where another web
  server answers, or an error in the settings. The settings file is not read at each try. After you correct
  it, send your message or press "Try again": LM Chat reads the file and connects again before it sends anything.
- If the model goes away in the middle of a chat, that turn ends with the error, and the status says "Not
  connected" until the server answers again. Nothing is sent again by itself, because a tool may already have
  changed something. Start the model, and press "Try again" or send another message.

### When something goes wrong

From 2.2 on, the window in Omniverse shows a card at the end of the chat when a turn fails, when there is no
connection and when an MCP server does not start. It has one sentence, with the host of the server or the name
of the model, and what the error said under "Details". A card about the connection goes when the server answers.
The others go with your next message, and that of an MCP server also when the server starts after all. The error of
a turn then stays in the chat as text.

| What happened | "Open settings" goes to |
|---|---|
| Nobody answers, too late an answer, or an answer that is not that of a model | Model |
| The key is refused, or there is none | Model |
| The model is not there, the server has none, or it does not accept the request | Model |
| The conversation or the answer is too long for the model | Model |
| The active profile is not in the settings | Model |
| An MCP server did not start | MCP |
| The turn used all its steps, or too many calls of tools were not valid | Limits |
| Too many requests, a payment that is due, an error of the server itself, an answer that the model declined, a proxy, a settings file that cannot be read, or a bug of LM Chat | no button, because no setting of the window helps |

"Try again" sends the same message again, and what you wrote in the prompt meanwhile stays there. If the failed turn had
nothing but your message, the new one takes its place in the chat. On a card about the
connection, it looks for the server at once, and then sends the message that could not be sent if that is still in the
prompt. After Stop, or in another chat, it leaves that message for you to send. On the card of an MCP server, it connects again from the start, which starts
all your MCP servers again.

If the turn changed the stage before it failed, the card says so. Those changes stay. When you try again, the
model gets a list of them and is told not to make them again. It is still the model that decides, so look at what it
asks for. If you do not want them, undo them first with Ctrl+Z.

At a limit there is no "Try again": the turn has an answer, and a new message goes on from there.

### API keys

For each profile, the window and the CLI use the first of these keys that there is:

1. The first variable of its `api_key_env` that is not empty, such as `OPENAI_API_KEY`.
2. From 2.2 on, the key that you save in the settings of the window. It is in a file of its own,
   `provider_keys.json`, in the folder of the settings file in use.
3. `api_key` of the profile in the settings file. It works as before: who has a key there, or in a variable, has
   nothing to do.

The CLI says at the start which one it is, and never shows it: `env:` and the name of the variable, `saved`, `file` or
`none`.

```json
{"keys": {"OpenAI": {"key": "<your key>", "server": "https://api.openai.com"}}}
```

- **Why another file:** people show their settings file when they ask for help. Do not show this one, and do not put
  it in a repository. On a server, a variable is better.
- **A saved key is only for the server that it was saved for:** the same `http` or `https`, host and port. If the
  address of the profile changes to another server, by hand, by the settings of a guide that you paste or by
  `LM_CHAT_BASE_URL`, the key is not sent there. If the profile has no other key, a notice in the window, or a warning
  of the CLI, names both servers. If the new one should get the key, save it again. The path of the address can change.
- A variable and `api_key` go to the address of the profile, whatever it is, as before. So look at the address and at
  `api_key_env` of the settings that you paste.
- When you save or remove a key, `api_key` of that profile goes empty in the settings file, so that a key that you
  removed is gone. That is also so where LM Chat does not look: in the fields of version 1, in a second profile of that
  name, and in `profile_changes` when the file has its own `profiles`. So an LM Chat before 2.2 that uses the same settings
  file does not have that key any more: it does not know `provider_keys.json`.
- If only one of the two files could be written, the message says what is left and where. A new key is saved before the
  old one goes, so none is lost.
- If `provider_keys.json` cannot be read, LM Chat works without those keys and says why, with the line and the column
  if it is not valid JSON. It does not overwrite such a file: correct it, or delete it and save the keys again. A file
  that has a field twice with different values, such as a second `keys` that somebody pasted, is not changed either.
- The file is written like the settings file: for its owner only (mode `0o600`), never half, with its own lock file,
  `.provider_keys.json.lock`, and a link stays a link. [What protects a key, and what does
  not](SECURITY_MODEL.md#secrets). If others can read it, such as a copy that you put back, LM Chat closes it to them
  when it reads it, with a warning in the log.
- Two settings files in one folder share it, by the names of their profiles.

### Fields from 2.2 on

All of them are optional. Without them, a file means what it meant in 2.1, except that
[Python is on](#python-after-an-update). A command-line option wins over them, as [always](#environment-variables).

| Field | Default | What it sets |
|---|---|---|
| `stage_changes` | `"ask"` | [What happens with a change of the stage](#stage-changes-without-asking) in the window and in the CLI: `"ask"` asks you each time, `"approve-writes"` makes what "Approve stage changes for this session" covers and still asks for the rest, and `"deny-all"` refuses every change, Python code and MCP tool. Other AIs on the stage open in Omniverse always ask |
| `allow_python` | `true` | Whether the AI is offered [`run_python`](#python-code-in-kit), in Omniverse and in the CLI. Each run asks. `false` [turns it off](#turn-python-off-or-on). If the file does not have it but has the older `allow_python_in_kit`, [that one decides](#python-after-an-update) |
| `use_mcp_servers` | `true` | `false` starts none of `mcp_servers`, in the window and in the CLI. So does a value that is not `true` or `false` |
| `mcp_start_timeout_s` | `60` | Seconds that each of `mcp_servers` has to start and list its tools. One page of that list can take half of it, or 30 s if that is more |
| `file_server` | `{"allow_writes": false, "save_on_exit": false}` | For the [MCP server for a USD file](MCP_SERVER.md): whether an AI can change the scene, and whether it is saved at the end if the server has a file to save to. With `allow_writes`, every AI client that starts that server can change the scene in memory without a click in LM Chat ([the options and the risk](MCP_SERVER.md#for-a-usd-file)) |
| `save_history` | `true` | `false` saves no chats of the window. So does `false` in Kit's own setting `/exts/orlandodorival.lm_chat/saveHistory`: one of the two is enough |
| `profile_changes` | none | What is different from the built-in profiles, by name, see below |
| `temperature`, in a profile | not sent | A number from 0 to 2 for each request to the model. Claude does not get it, because its API takes none. If another model refuses it, LM Chat asks again without it, and does not send that value again while it is connected. A note in the chat, or a line of the CLI, says so once, and so does the setting on the tab Model |
| `max_output_tokens`, in a profile | not sent | The most tokens of an answer, a whole number above 0 |

- `stage_changes`, `allow_python` and `allow_writes` can take protection away. A value that is not exactly one of
  the valid ones, such as `"true"` in quotes, counts as `"ask"` or `false`, with a warning in the log. So does a field
  that is in the file more than once, unless all of them say the same. With `"deny-all"` among them,
  `stage_changes` is `"deny-all"`.
- `use_mcp_servers` starts programs, so it goes the same way: a value that is not `true` or `false`, or a `false` among
  several, starts none, with a warning in the log.
- With any other value that is not valid, the field counts as its default, with a warning in the log.

`profile_changes` keeps the built-in profiles and changes what you write. For example:

```json
{"schema_version": 2,
 "active_profile": "My server",
 "profile_changes": {
   "OpenAI": {"default_model": "<model id>", "temperature": 0.2},
   "My server": {"kind": "openai_compat", "base_url": "http://gpu:8000/v1"},
   "Ollama": null}}
```

- A built-in profile keeps every field that is not there, also when a later version of LM Chat has another address
  for it. Another name is one more profile, with the same fields as in `profiles`. `null` takes a profile out of the
  list.
- It counts only while the file has no `profiles` that can be used: those are all the profiles that there are. LM Chat
  itself writes a change of a profile to the one that counts.
- A version before 2.2 does not know the field, and uses the built-in profiles without the changes, so with their
  usual addresses. If you use such a version with the same file, give your own server a name of its own instead of
  changing the address of a built-in profile: the old version then falls back to LM Studio, and sends nothing to
  the usual address.

### How the window asks

Before a change of the stage, code or a call to an MCP server, LM Chat asks in an amber card at the end of the chat,
and the window comes to the front. For a change of the stage, the card has a line for each thing that it does, with the
value of now where LM Chat is sure of it: `Set /World/Table: translate (0, 75, 0) -> (0, 85, 0)`. Code and calls are
there in full.

- It also asks before the AI [plays the scene](#scenes-that-move-and-react), and when you press Play in a scene with a
  program that you have not approved. The card of a program has all of its code.
- While it waits, the header says "Waiting for you", and the line above the prompt "Waiting for your approval." The list
  of chats makes room for the card, and comes back after it. If you scroll away, **Show it**, next to that line, brings
  you back.
- If [the settings](#the-settings-panel) are open, the window goes to the chat, and stays there after your answer. If you
  open them again before you answer, their header says "Waiting for you" too.
- **Approve** and **Deny** are off for about half a second when the card comes up, and again each time it moves, so
  that a click for something else does not answer. No key answers.
- If another question comes right after your answer, the first line of its card says so, and what you answered before.
- Closing the window says no, also with **Window > LM Chat**. **Stop** ends the turn, and its question with it.

### Stage changes without asking

`stage_changes` is for where there is somebody to ask: the window, and the CLI. In [the panel](#the-settings-panel) it is
**When the AI wants to change the stage**, in the tab **Permissions**. When you change it in the file, what allows less
counts from your next message, and what allows more
[when you open LM Chat again](#changing-the-settings-while-lm-chat-is-open), or when you press **Use it here now** in the
panel. For one run of the CLI, its [options](CLI.md) win.

- **`approve-writes`** is as if you had already ticked "Approve stage changes for this session", in every chat and on
  every stage. Changes run without a question, deletions included, and you can undo them. So does `play_scene`, unless
  it has to turn on the physics engine. A change that can run code or make USD contact another machine still asks, and
  so does every call of `run_python` and of an MCP server, and every program that is to be kept in a scene or comes with
  one.
- **`deny-all`** refuses at once, without a question, every change, `play_scene`, `run_python`, `add_scene_script` and
  every tool of an MCP server. The model is told which setting refused the call, so that it can tell you.
- While one of the two is on, the status of the window says so after "Ready". With `approve-writes` the window also has
  the button "Ask again": from then on it asks, until you press **Use it here now** in the panel, turn the extension off
  and on, or restart Omniverse.
- It says nothing for the changes that [other AIs](MCP_SERVER.md#for-the-stage-open-in-omniverse) ask for: each of
  them needs your click, always. Nor for Omniverse without a window, where `approval_without_window` decides.

## Changing the settings while LM Chat is open

From 2.2 on, LM Chat looks whether the settings file, or the file of the [saved keys](#api-keys), changed: before each
message in the window and in the CLI, and before each call in the [MCP server for a USD file](MCP_SERVER.md#for-a-usd-file).
It is the same whether you changed it in an editor or a program did (`app/settings_in_use.py`). What you apply in
[the panel](#the-settings-panel) of a window is different in that window: your click is there, so it counts from your
next message at the latest, except **Keep my chats** (`save_history`).

| What changed in the file | When it counts |
|---|---|
| **It allows less:** `stage_changes` or `approval_without_window` nearer to `deny-all`, Python off, `use_mcp_servers` off, an MCP server off, gone or changed, `allow_writes` off | At the next message, or the next call. An MCP server that is not allowed any more is stopped first |
| **It allows more:** any of those the other way round, and a new MCP server | When you open LM Chat again |
| The profile, its model, address, key or limits, `budgets` and `mcp_start_timeout_s` | At the next message |
| `save_history`, `activity_log` and `activity_detail` | When you open LM Chat again |
| `save_on_exit` | When that MCP server ends |

- **LM Chat tells you.** One notice says which profile, model and server it uses now, and where its key comes from,
  before anything is sent there. It also says what you lost, and once what waits until you open LM Chat again. The window
  shows it in the chat, the CLI writes it on stderr, and the MCP server writes it in its log.
- **Why more permission waits.** An AI can have a tool that writes files. If the file counted at once, one approved call
  could turn off the question before all the next ones. A click in the window, and to open LM Chat again, are things that
  only you do. In the window, press the gear, and **Use it here now** next to what waits. Or turn the extension off and on
  in **Window > Extensions**, or restart Omniverse, or start the CLI again. For the MCP server, let your AI client start
  it again.
- An MCP server whose `command`, `args` or `env` changed is another program. The old one is stopped, and the new one waits
  until you open LM Chat again, or allow it in the panel.
- An answer that is being written ends with the settings that it began with. Only two things that you apply in the panel
  of its window count in it: changes that ask or are refused, and Python off ([more](#the-settings-panel)). An MCP server
  that you turn off is stopped before your next message, and until then each call of its tools still asks.
- An option of the CLI, and a [variable](#environment-variables), still win over the file.
- If the file is not valid JSON at that moment, for example because you are in the middle of an edit, or if it cannot be
  read, the chat goes on with the settings that it had. LM Chat says so once, and looks again at the next message. If the
  file is gone, the built-in settings count. They have Python on: if it was off, that waits until you open LM Chat again,
  as everything that allows more.
- Another model or address, or a change of the MCP servers, needs a new connection. LM Chat makes it before it sends your
  message, and the chat goes on where it was. If it cannot connect, the message is not lost: the text goes back to the
  prompt, or the CLI says that it was not sent. The next message tries again. The window does so while the server of the
  model may come back; after another error, such as a wrong key, correct the settings first.

## Approvals without a window

A change to the stage, code and the tools of MCP servers need an approval. On a server without a screen there
is no window and nobody to answer, so a rule that you choose before the start decides at once. It is the
field `approval_without_window` of the settings file, or the variable `LM_CHAT_APPROVAL_WITHOUT_WINDOW`, which
wins over the file:

| Value | What runs |
|---|---|
| `deny-all`, the default | Nothing that needs an approval. The model can only read the stage |
| `approve-writes` | The changes to the stage that "Approve stage changes for this session" covers in the window |

- **No value approves code.** Without a window the model is not offered `run_python` and `add_scene_script`, and the tools
  of MCP servers are always refused. So is a change that can bring in code or make Omniverse contact another machine, such
  as the code of a Script Node ([the list, and what it misses](SECURITY_MODEL.md#what-is-not-protected)). A program that
  comes with a scene does not run.
- The model is told that the call is not allowed here and that nobody was asked, and the chat goes on.
- Any other value is `deny-all`, with a warning in the log that names the valid ones. So is the field more than
  once in the file, unless all of them say `approve-writes`. Write the values exactly as they are here.
- When you change the field to `deny-all`, that counts from the next message.
  [`approve-writes` counts](#changing-the-settings-while-lm-chat-is-open) when the extension or Omniverse starts again. So
  does the variable, in both directions.
- With a window, this setting does nothing: LM Chat asks, or [`stage_changes`](#stage-changes-without-asking)
  decides. The CLI ignores it too: there, `stage_changes` and its [options](CLI.md) decide.
- It is for the chat only. [Other AIs](MCP_SERVER.md#for-the-stage-open-in-omniverse) can change nothing without a
  window, also with `approve-writes`: they only read.

**A time limit.** `approval_timeout_s`, in `budgets`, is how many seconds a request for approval waits for an
answer. By default it is `null`: the question waits until somebody answers. When the time runs out, it goes away,
the call does not run, and the model is told that nobody answered. An approval after that changes nothing. It is
not a denial, so the model may ask again. The CLI has no such limit: a line that you type late would answer its next
question. The questions of other AIs do not use it: they always wait 50 seconds at most.

## Python code in Kit

`run_python` lets the model run Python code inside Omniverse, for what its other tools cannot do. To animate a scene, give
it physics or have it react, the model has [tools that need no code](#scenes-that-move-and-react). From 2.2 on it is on by default, in the window and in the
[CLI](CLI.md). Before each run, LM Chat shows you the code and asks. Nothing runs until you approve it.

- **Each run asks.** No approval is remembered. "Approve stage changes for this session", `approve-writes` in
  [`stage_changes`](#stage-changes-without-asking) and the option `--approve-writes` do not cover it. `deny-all` refuses
  it without a question.
- **It is not a sandbox.** The code has every right of the Kit process: your files, the network, other programs. Ctrl+Z
  does not undo changes that it makes with the USD API directly, nor changes to files, settings or the network. So read
  the code before you approve it. If you will not, [turn Python off](#turn-python-off-or-on). The
  [security model](SECURITY_MODEL.md#run_python-is-trusted-code-not-a-sandbox) says what protects you and what does not.
- **Code can go on after the run.** Code that runs on each frame is approved once. Then it runs, without another
  question, until other code ends it or Omniverse closes. Turning Python off does not end it.
- **It is offered only where somebody can say yes.** That is not so in Omniverse [without a
  window](#approvals-without-a-window), nor in the CLI when stdin or stderr is not a terminal. In that case, the option
  [`--enable-run-python`](CLI.md) of the CLI offers it all the same, and then each call is denied. No
  [MCP server of LM Chat](MCP_SERVER.md) serves it.

### Turn Python off or on

To turn it off, press the gear at the top of the LM Chat window, open the tab **Permissions**, untick **Let the AI run
Python** and press **Apply**. Or write `"allow_python": false` in the [settings file](#settings-file-and-keys). Both
hold for the window and for the CLI. For one run of the CLI, use `--no-run-python`.

- In the panel it counts at once: an answer that runs gets no more Python. In the file it counts from your next message.
- The model then has no tool for Python, and is told so. When you ask for something that needs it, the model in the
  window is told to say how you turn it on.
- If you have no settings file, create `.omni_lm_chat/settings.json` in your home folder (on Windows,
  `%USERPROFILE%\.omni_lm_chat\settings.json`), or the file that `LM_CHAT_SETTINGS_PATH` names, with only this. The rest
  keeps its defaults:

  ```json
  {"schema_version": 2, "allow_python": false}
  ```

  In Notepad, choose "All files" when you save it. A file named `settings.json.txt` is not read, nothing says so, and
  Python stays on.

To turn it on again, tick **Let the AI run Python**, press **Turn it on**, which is next to its risk, and then **Apply**.
It counts from your next message. Or set `allow_python` to `true` in the file: that counts when you press **Use it here
now** in the panel, or when LM Chat starts again
([why it waits](#changing-the-settings-while-lm-chat-is-open)). **Restore this tab**, on **Permissions**, and **Apply**
turn it on too, because that is how LM Chat comes.

What the file can say:

- Without `allow_python`, Python is on, unless the file has `allow_python_in_kit` with something else than `true`
  ([below](#python-after-an-update)).
- `allow_python` with `false`, or with a value that is not `true` or `false`, such as `"true"` in quotes, is off. So is
  the field twice, unless both are `true`. The log has a warning when it is not a plain `false`.
- Any error that makes the file invalid JSON, such as a missing comma or `True` in place of `true`, stops LM Chat from
  connecting, and the window says so. There is one exception, for `allow_python_in_kit`, in the next section.

### Python after an update

`allow_python_in_kit` is the field that turned Python on in 2.0.1, 2.0.2 and 2.1.0, only in Omniverse. Without it,
Python was off there. Those versions never wrote it by themselves. In 2.0.0 there was no such field, and Python was
always on in Omniverse. From 2.2 on:

| The file has | After the update |
|---|---|
| Neither field, or there is no file | Python is on |
| `"allow_python_in_kit": true` | Python stays on, and is on in the CLI too |
| `"allow_python_in_kit": false` | Python stays off, and is off in the CLI too, until you turn it on. You put that line there, or it came with the example that this page had before 2.2 |

- Any other value of `allow_python_in_kit`, or the field twice, counts as `false`, with a warning in the log. So does
  another name with `python` in it that says no, such as `"Allow-Python": false` or `"disable_python": true`.
- If the file has `allow_python` too, that one decides, and `allow_python_in_kit` says nothing.
- In versions before 2.2 the model told people to add `allow_python_in_kit` by hand, and a comma was often left out. So
  if the value is `true` or `false`, a comma that is missing before or after this field, or one too many after it, does
  no harm: the file is read as if it were right, and the log has a warning. LM Chat does not correct the file, unless you
  apply something in the panel, which writes it. So correct it yourself, because other programs may refuse it. The
  [MCP server for a USD file](MCP_SERVER.md#for-a-usd-file) does, and then only reads.
- If you go back to a version before 2.2, only `allow_python_in_kit` counts there, so Python is off unless it is `true`.
  When you turn Python off or on in the panel, LM Chat writes both, if the file has the older one.

### Programs of a scene

With Python on, the model also has `add_scene_script`, which keeps a program in the scene
([what it is](#scenes-that-move-and-react)). With Python off:

- The model is not offered the tool, and a call of it is refused.
- **No program of a scene runs,** also not one that you approved before or one that comes with a file. You are not asked
  about it. When the scene plays, the chat says which program did not run and that Python is off. Everything else in the
  scene goes on: animation, physics and reactions need no Python.
- A program that runs when you turn Python off goes on until the scene stops: press Stop. If you turn it off while an answer
  is being written, a program that you approved before can still start until your next message.

It is the same until LM Chat has connected to a model, because until then it has not read what the settings allow. With a
`default_model` in the profile, that does not need the server of the model to be there.

## Without a window

The Kit setting `/exts/orlandodorival.lm_chat/window` says whether LM Chat creates its window:

| Value | Window |
|---|---|
| `auto` (default) | If the app has an interface: `omni.ui` and a main window (`omni.kit.uiapp` or `omni.kit.mainwindow`) |
| `on` | Always, if `omni.ui` is there. If it is not, the log has a warning and LM Chat goes on without the window |
| `off` | Never |

`true` and `false` work as `on` and `off`. Any other value counts as `auto`, with a warning. Set it in the
`.kit` file of your app or when you start it, for example with `--/exts/orlandodorival.lm_chat/window=off`. It
is read when the extension starts. If you turn on the interface of a running app later, turn LM Chat off and
on to get its window.

> Tried on Windows, with the Kit SDK 110.4.2 and a local model. Not on Linux yet ([QA matrix](QA_MATRIX.md)).

- `--no-window` hides the window of an app, but the app keeps its interface, so `auto` still creates the chat
  window and LM Chat waits for an approval that nobody can give. For such an app on a server, use `off`.
- Without the window there is nobody to ask, so [a rule decides](#approvals-without-a-window). By default the agent only
  reads: every change is refused, and the model is told so. `run_python` and `add_scene_script` are not offered, and the
  tools of MCP
  servers are always refused.
- [The reactions of a scene](#scenes-that-move-and-react) run without a window too, if the app has `omni.timeline`. Its
  programs do not, because nobody can approve them, and the log says so.
- The chat has no tool to save the stage. If the rule allows edits, your code has to save them before it closes the
  app. The example below shows where.
- The status, the notices and the errors of the model's server go to the log. What was said in the chat
  does not: of a message that could not be sent, the log says why, without its text. But some servers repeat
  part of a request in the error with which they refuse it. LM Chat cuts that text to 300 characters and
  takes the key out. Kit shows only warnings and errors in the console unless you start it with `--info`.
- The settings file, the environment variables and the saved chats work as with the window.

Python code inside the app sends the messages. For example, `ask_lm_chat.py`:

```python
import asyncio

import omni.kit.app
import omni.usd
from orlandodorival.lm_chat.kit.extension import get_extension


async def ask(text: str) -> str:
    controller = get_extension().controller
    for _ in range(600):  # up to a minute, for the server of the model and the MCP servers
        if controller.connected:
            break
        await asyncio.sleep(0.1)
    before = len(controller.history)  # the last saved chat goes on
    turn = controller.submit(text)
    if turn is None:  # it cannot connect, or another message has no answer yet
        return controller.status
    await turn
    new = controller.history[before:]
    if not new:  # not sent: the model is still not there
        return controller.status
    return new[-1].content if new[-1].role == "assistant" else "No answer. The log says why."


async def main() -> None:
    try:
        opened, error = await omni.usd.get_context().open_stage_async("C:/scenes/robot.usda")
        print(await ask("What is in the stage?") if opened else error)
        # LM Chat does not save. With "approve-writes", save here what it changed, for example in a new file:
        # if opened:
        #     await omni.usd.get_context().save_as_stage_async("C:/scenes/robot-edited.usda")
    finally:  # without this, an error would leave Kit running
        omni.kit.app.get_app().post_quit()


asyncio.ensure_future(main())
```

Kit runs a script with [`--exec`](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/107.0.3/guide/python_scripting.html):

```text
kit --no-window --ext-folder <folder> --enable omni.kit.loop-default --enable orlandodorival.lm_chat --exec ask_lm_chat.py
```

## What the agent did

LM Chat can write one line in the log for each turn and one for each tool call, so that the owner of a server
knows what it did (`app/activity.py`). The field `activity_log` of the settings file, or the variable
`LM_CHAT_ACTIVITY_LOG`, says how:

| Value | Lines |
|---|---|
| `text` | `LM-Chat tool: name=value name=value ...`, where `-` means that there is nothing, or that it is not known |
| `json` | One JSON object on each line, for a system that collects logs. `null` is the `-` of the text |
| `off` | None |

With `null`, or without the field, it is `text` in Omniverse and `off` in the CLI. In Omniverse the lines go to
Kit's log at the info level, or as a warning if the turn failed. To see them in the console too, start Kit with
`--info`. Kit puts its own prefix before each line, also before the JSON. The CLI writes them on stderr, without a
prefix ([`--activity-log`](CLI.md)). LM Chat writes no file of its own and sends them nowhere: systemd, Docker or
your log system keep them.

| Field of a call | |
|---|---|
| `type` and `time` | `tool`, and when the call ended, in UTC (RFC 3339). Only in JSON |
| `turn` | The number of the turn. It starts at 1 with the process |
| `tool` | The name of the tool. Nothing if the model asked for a tool that does not exist |
| `effect` | What the tool says that it does: `read`, `write` (changes the stage, or plays the scene) or `external` (code and MCP servers) |
| `outcome` | `ok`, `tool_error`, `invalid_arguments`, `not_an_object`, `unknown_tool`, `denied`, `auto_denied`, `repeated_denial`, `unanswered`, `stage_changed`, `timeout`, `unexpected`, `not_prepared`, `cancelled` or `not_executed` |
| `ran` | Whether the tool started. A `write` or `external` call that ran may have changed something, also if it failed |
| `decided_by` | Who or what approved or refused it, see below |
| `run_s` | How many seconds the tool took, without the wait for the approval |
| `error` | The kind of the error |
| `asked_by` | Only in the lines of [another AI, on the stage open in Omniverse](MCP_SERVER.md#for-the-stage-open-in-omniverse): `other_ai`. They have no `turn`. The name that it gives itself is not in them, because it can be any text. A change that you approved after the other AI stopped waiting was not made, and has no line |

| `decided_by` | |
|---|---|
| `not_needed` | The tool only reads |
| `user` | The user answered the question |
| `session` | The user had approved the changes of the stage for the session |
| `setting:approve-writes`, `setting:deny-all` | [`stage_changes`](#stage-changes-without-asking) of the settings file, in the window or in the CLI |
| `setting:python-off` | You turned Python off in the settings of the window while the answer was running |
| `rule:deny-all`, `rule:approve-writes` | [The rule for no window](#approvals-without-a-window) |
| `option:--deny-all`, `option:--approve-writes` | The option of the CLI |
| `no_terminal` | The CLI had no terminal to ask in |
| `nobody` | Nobody answered: the time ran out, the turn was stopped, another stage was opened or LM Chat was closing |
| `not_asked` | The call was wrong, the user had already denied it in this turn, or another stage was open. For another AI also: there is no window, the chat was working, there was a pause after several questions, or the change was too long to show |
| `gate_failed`, `unknown` | The code that asks failed, or did not say it |

| Field of a turn | |
|---|---|
| `type`, `time` and `turn` | As above. `type` is `turn` |
| `outcome` | `completed`, `tool_budget_exhausted`, `repair_budget_exhausted`, `provider_error`, `stopped` or `failed` (a bug) |
| `started`, `duration_s` | When it started, in UTC, and how many seconds it took, with the wait for approvals |
| `model` | The model |
| `requests` | How many requests went to the model, those that were sent again included. One that the server refuses and that goes again at once without a field that it does not know counts once |
| `input_tokens`, `output_tokens` | The tokens that the server reported for them. Not known is not 0: it is `-` or `null` |
| `requests_without_tokens` | How many of the requests did not report all their tokens. If it is not 0, more tokens than those may have been used |
| `tool_calls` | How many lines of calls the turn has |
| `no_answer`, `cut_by` | Whether the model gave no answer, and what cut it: `output_limit`, `content_filter` or `context_window` |
| `error`, `http_status` | The kind of the error of the model's server, such as `auth`, `rate_limit` or `network`, and its HTTP status |

**What is not in it.** Neither the messages, nor the content of the stage, nor the arguments and the results of the
tools, nor any key. With `"activity_detail": true`, or `LM_CHAT_ACTIVITY_DETAIL=true`, each line also has
`error_text`: the first 300 characters of the error. That text comes from the model's server, from an MCP server, from
USD or from Python code that failed, with what it printed, and it can quote the conversation or the stage. Every key of the settings, and of the variables that they
name, is replaced in it by `[redacted]` ([what counts as a key](SECURITY_MODEL.md#secrets)).

**How it is doing now.** You can ask for the state: `/status` in the CLI, or `await get_extension().status()` from
Python code in Omniverse (`app/status.py`). It is found when you ask, never in the background:

| Field | |
|---|---|
| `connection` | `connected`, `not_connected`, or `unknown` if the model's server answers but has no list of models. It asks for that list, which costs nothing, and waits up to 5 seconds |
| `why` | What is wrong, if it is not `connected`. A local server that is busy with an answer can take longer than those 5 seconds |
| `model` | The model |
| `mcp_servers` | The name of each MCP server that is turned on, and whether it runs |
| `mcp_servers_starting` | From 2.2 on, the names of those that do not run yet and have not failed: they are still starting. In JSON it is there only while there are some |
| `turn_running` | Whether a turn is running. Its chat is saved just after it ends: to wait for that too, `await` the task that `submit` returned |
| `unsaved_changes` | Whether the stage has changes that are not saved. `None` (`null`) if no stage is open |

`to_json()` of the result gives the same as a JSON object.

## The chat window

- At the top, the name of the model and the gear open [the settings](#the-settings-panel), **Chats** shows and hides
  the [saved chats](#saved-chats-in-the-kit-window), and **New** starts an empty one. **Stop** is next to **Send**, only
  while something runs.
- If you close the window, an answer that runs goes on, and a question about a change opens the window again. From 2.2 on,
  you open it yourself with **LM Chat** in Omniverse's menu **Window**. The entry has a mark while the window is open, and
  another click closes it, which is the same as its close button. An app can lack that menu: there, the window comes back
  when the LM Chat extension or the app starts again.
- What the model did with its tools is one folded line, such as "Read the stage, 2 steps", "Changed the stage, 3 steps",
  "Played the scene, 1 step" or "Used blender-files, 1 step", with the name of the MCP server. ", 1 failed" counts the
  calls that did not work, those that you denied included. Click the line to see each call and its result, and what came
  from outside, which is marked as such. While a call runs, the line says so.
- The reasoning of a model that shows it is a folded line too: "Thinking...", then "Thought for 12 s". It is
  there while the chat is open. A chat that you open again does not show it.
- Models write their answers in Markdown. The window takes its signs away: headings are larger, code is in a dark box,
  and a link shows its address after its text. It has one weight of letters, so bold words look like the others. An
  asterisk that is not such a sign stays, as in `*.usd`, but `*Light*` outside of code is read as one. What you wrote,
  errors, results of tools and questions about a change are always shown as they are.
- The small button next to what you sent, and below each answer, copies the whole text of that message, with its line
  breaks. It is the text as the model or you wrote it: a character that the window can only show as a code, or not at
  all, is copied as itself. Only control characters are not, because a terminal can take them for keys: each one becomes
  a "�". The button of what you copied last has another color. Nothing else goes into the clipboard. While an
  answer is being written, you get what is there so far.
- The window can be 320 points wide. Text wraps, and what is on a button or in a folded line is shortened with
  "...". Of a folded line, the number of steps always stays.
- What each line says, and what is drawn, is in `kit/_plan.py`, how an answer is read in `kit/_markdown.py`, and the
  colors are in `kit/_theme.py`. There is no setting for them.

## Scenes that move and react

From 2.3 on, you can ask for a scene in which things move, fall, collide and react, for example "Make a door that opens
when a box comes near it and closes when it goes away".

> It has not been tried in Omniverse yet ([QA matrix](QA_MATRIX.md)). The tests run it without Omniverse, on real USD scenes
> and with a simulated timeline.

| Tool | What the AI does with it | Question |
|---|---|---|
| `apply_motion_ops` | `animate`: a value has keys over time. `set_physics`: an object falls and is pushed, or holds the others, with a mass, friction and bounce. `add_joint`: a hinge, a slider, a ball joint or a fixed one, with limits and a motor. `react`: an object goes to another state and back when something comes near, with a key, with a click, or after another object that reacts | As any change of the stage. One undo step |
| `play_scene` | Plays the scene for some seconds, stops it, and reads what moved. Or presses Play, Pause or Stop for you to watch | As a change of the stage. If it has to turn on the physics engine, it asks also when you approved the changes in advance |
| `add_scene_script` | Keeps a Python program in the scene, for logic that `react` cannot do. Only with [Python on](#programs-of-a-scene) | Always, with the whole code |

- **Press Play in Omniverse** to see it, or ask the AI to play it. Stop puts everything back where it was. Stop the scene
  before you change it.
- **Keys and clicks:** a reaction can wait for a letter, a digit, an arrow or Enter. The space bar is not among them,
  because it plays and pauses the scene. Keys do not count while you write in the window of LM Chat. A click selects the
  object, as always, and LM Chat then clears the selection, so that you can click again.
- **When something does not work,** the chat says it once for each time that you press Play: a program that did not run, a
  reaction that lost its object, or a physics engine that is off.
- **Physics needs `omni.physx`,** the physics engine of Omniverse. If the scene has an object that falls and the engine
  is off, `play_scene` asks to turn it on, until you close Omniverse. When you press Play yourself, the chat only says
  that it is off.
- **A program in a scene that you open** asks before it runs, the first time that the scene plays, with its code. Your yes is
  for that code, until you close Omniverse. After a no it does not ask again until you open another stage.
- **Who needs LM Chat:** animation and physics are standard USD, and work in every program that plays them. Reactions and
  programs only run where LM Chat is on ([why](architecture/overview.md#why-lm-chat-runs-the-logic-itself)).
- The [command line](CLI.md) plays the same scenes, without physics.
- What a scene from somebody else can do, and what it cannot:
  [security model](SECURITY_MODEL.md#scenes-with-logic-of-their-own).

## Saved chats in the Kit window

- Saved chats can be filtered by title only; there is no search in message text.
- Each chat is a file `<id>.jsonl` (`app/history.py`): a header, and one line for each save, with the
  messages that it added. So a save takes as long in a long chat as in a short one. If Kit or the
  computer stops in the middle of a save, that turn is lost and the rest of the chat is whole.
- The save after a turn runs next to Omniverse, not in its way: you can send the next message at once. What
  needs the saved chats (open, new, delete, Refresh, export, import) and closing Kit wait for it first, which takes
  milliseconds. If the disk does not answer, closing gives up on that save after two seconds, and the last
  turn may be lost.
- `index.cache`, in the same folder, has the title, the date and the number of messages of each chat, so
  that a start does not read them all. It is safe to delete: the next start reads the chats and writes
  it again. When that takes more than a moment, as with hundreds of long chats, the window opens with the
  newest ones, and the others come into the list while you work.
- The folder can have files of other programs, and also the settings of LM Chat. They are not listed, moved or
  deleted. A file is a chat if it says so: it has `messages`, and `schema_version` or the `session_id` of 1.x.
- You can edit a chat file by hand, with no LM Chat open. If a tool call has no result there, a request to the
  model says so in its place, and the file stays as you wrote it. A message whose text is not text, such as a
  list, makes the file a damaged one, so that nothing of it is lost.
- Chats of 2.0, in `<id>.json` files, open as before, and LM Chat does not change those files. When you go
  on with one, the whole chat goes to a new `.jsonl` file, whose name starts with the old one, and the list
  shows only that one. If you go back to 2.0.2, you find the chat as 2.0.2 left it, without what you added
  since. What you then add there is listed here as a chat of its own. Deleting the chat here deletes both
  files, but deleting it in 2.0.2 leaves the new one. Chats that you started here do not show in 2.0.2.
- Chats of 1.x can be opened, and their files are not changed either: going on with one saves a copy as a
  new chat, and the old one stays in the list.
- A turn that you stop is saved if a tool that can change something had started, and otherwise it
  leaves nothing. This includes the turn that closing Kit stops. A turn that a provider error ends
  stays in the open chat and is saved with the next turn that ends well, when you open another chat
  or start a new one, or when Kit closes. It is lost if Kit crashes before that.
- If a chat cannot be saved when you leave it, it stays open until you click "Discard and
  continue" or a save works; closing Kit then tries once more. If the chat's file is locked, it
  saves a separate copy. What is not saved is lost only if nothing can be written, for example on
  a full disk.
- Run one Kit app with LM-Chat per history folder at a time, containers that share the folder
  included. A second one opens the same newest chat. No turn is lost and no file is damaged, but one chat
  can become two:
  - If the other app added turns to the chat, or changed it in any other way, your version goes on as a
    separate chat, with the same title. A notice says so, once, and the list shows both chats.
  - If the other app deleted the chat, the save after a turn that ends well brings it back. Leaving a chat
    with an unsaved turn saves it as a new chat, and a notice says so. Closing Kit saves nothing, so a
    deleted chat stays deleted. The exception is a damaged chat that was moved to quarantine: closing
    saves it too.
- Of a long chat, the window shows only the newest turns, and its first line says so. When there are more than
  320 blocks of text (headings, messages, reasoning, tool calls and results), 400 widgets of `omni.ui` or
  400,000 characters, the oldest turns go until half of that is left: about 16 turns with three tool calls each,
  or 22 short questions and answers. The chat itself stays complete: its file and what the model gets do not
  change. The limits are in `kit/_transcript.py`; there is no setting.
- `scripts/measure_turns.py` runs a chat of 500 turns without Omniverse, with a simulated model and the real
  chat logic, tools, stage and files. On a Linux container with 4 cores, the chat was on the disk 1 ms after
  the end of a turn, at turn 50 and at turn 500. 2.0.2 took 8 ms and 52 ms, and the window waited for it. The
  whole turn, without the time of the model, took 1.1 to 1.4 times as long at turn 500 as at turn 50; what
  still grows is the building of the request. The memory of the process grew by 2%.

### Export and import a chat

- **Export this chat,** below the list of **Chats**, writes the open chat to a new file in the folder `exports`, next
  to the saved chats. It has what the window shows, also a turn that is not saved yet. The whole path is in a notice,
  and in a field from which you can copy it. **Open folder** opens that folder in the file manager.
- The file has all that you, the model, the scene and the tools said in the chat, and none of the keys of your settings.
  Look at it before you send it to somebody.
- **Import a chat** asks for the path of such a file. You can paste it with the quotes that Windows puts around it. A
  name without a folder is a file in `exports`. A path on another computer (`\\server\share`) is not taken: copy the
  file to this one first. The chat is added as a new one and opens. None is replaced, also if you import the same
  file twice.
- The model gets all of an imported chat with your next message, so
  [import only those of people that you trust](SECURITY_MODEL.md#imported-chats). What the chat says was approved gives
  no permission.
- An exported file can be imported, and so can a `.json` chat file of 1.x or 2.0, up to 10 MB and 50,000 messages and
  tool calls, 5,000 in one turn. Of any other file, a notice says in one sentence why not, and nothing changes. An
  export of more than 10 MB says so. A `.jsonl` file of the saved chats needs no import: copy it to their folder and
  click **Refresh**.
- Neither is done while a turn runs. The [command line](CLI.md) has `--list-chats`, `--export-chat` and `--import-chat`
  for the same chats.
- There is no file dialog: those of Kit are extensions of their own, and an app may not have them.
