# Configuration

The Kit window and the CLI read the same settings file and the same
[environment variables](#environment-variables). Paths in this page are relative to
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
  of the Gemini adapter when a key is set. LM Studio has been used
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
  a notice below it says which one. The notice is not saved: when you open the chat again, the answer is
  there without it.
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
| `LM_CHAT_STORAGE_PATH` | The folder of the saved chats, instead of `~/.lm_chat/sessions`. The CLI saves no chats | none |
| `OPENAI_API_KEY` and the others of the table above, or those in `api_key_env` | API keys | none |
| `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` | The [proxy](#proxy) for the connection to the model | none |

- **Order:** a CLI option wins, then the variable, then the settings file, then the built-in default.
  What a variable sets holds for that run and is never written to the settings file. Set the variables
  before you start Omniverse or the CLI: a running program does not see a later change.
- **`LM_CHAT_BASE_URL` also says where the key goes.** The key of the profile is sent to that address,
  as a gateway needs. The CLI shows the address at the start, without a user or a password in it.
  For your own OpenAI-compatible server, `LM_CHAT_PROVIDER=lm_studio` sends no key, and
  `LM_CHAT_PROVIDER=openai` sends `OPENAI_API_KEY`.
- **With another `--provider`,** `LM_CHAT_BASE_URL` and `LM_CHAT_MODEL` are not used, and a warning
  says so: they belong to the provider of the variables or of the settings file, and one provider's
  key must not go to the server of another.
- An unknown provider or an address that is not valid is an error: the CLI exits with 2, and the window
  says "Not connected" with the reason. If the file of `LM_CHAT_SETTINGS_PATH` does not exist, the built-in
  settings are used, with a warning.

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

## Settings file and keys

- At startup the extension reads `~/.omni_lm_chat/settings.json`, or the file that
  `LM_CHAT_SETTINGS_PATH` names (`default_settings_path` in `app/settings.py`). By default it is
  the same file v1 used. A v2 file looks like this (the module docstring of `app/settings.py` has the full schema):

  ```json
  {"schema_version": 2,
   "active_profile": "LM Studio",
   "profiles": [{"name": "LM Studio", "kind": "openai_compat",
                 "base_url": "http://localhost:1234/v1", "default_model": ""}],
   "mcp_servers": [{"name": "files", "command": "my-mcp-server", "args": [], "enabled": true}],
   "budgets": {"max_tool_rounds": 8, "max_repairs": 2},
   "allow_python_in_kit": false}
  ```

  A v1 file is read too. A missing file gives built-in defaults with LM Studio active.
  Invalid entries are skipped with a warning that names the entry, never a value.
  `mcp_servers` is a list. In each server, `args` holds only strings, `env` has only string
  values (`"8080"`, not `8080`), and `enabled` is `true` or `false` without quotes. A server
  that breaks one of these rules is not started.
- Each MCP server has 60 s in total to start and list its tools (`tools/mcp.py`). One that does
  not is stopped and skipped, with a message, and the others still work.
- API keys: each profile can name environment variables in `api_key_env`. The first
  non-empty one wins; the key stored in the file (`api_key`) is the fallback. An empty
  key sends no auth header.
- With no `default_model`, the first model the provider lists is used
  (`choose_model` in `app/compose.py`).
- `context_window` in a profile, a whole number like `32768`, says how many tokens a request and its answer
  can have together. Set it when the server does not tell it, or to keep requests shorter. It belongs to the
  profile, so change it when you use another model there. A value above the real window makes long chats
  cost a refused request again.
- Settings and history files are written atomically with mode `0o600` in a `0o700`
  directory (`app/_files.py`; best effort on Windows). Chat sessions go to
  `~/.lm_chat/sessions`, or `$LM_CHAT_STORAGE_PATH` when set (`app/history.py`). They
  hold messages only, never API keys or headers. If a chat cannot be saved after a turn, the
  turn stays as it ended and a notice says why. A session file that is not valid JSON
  (v1 files too), or a v2 file that is not a valid session, is moved unchanged to
  `quarantine/` in that folder, and the window names it. v1 chats can be opened, but the
  content of their files is never changed: going on with one saves a copy as a new chat. Set
  `/exts/orlandodorival.lm_chat/saveHistory` to false to keep chats in memory only.
- `repr` hides secrets: `ProviderConfig` leaves out `api_key` and `extra_headers`, and
  `McpServerConfig` shows only how many `args` and `env` entries it has. Provider error
  text is redacted (`providers/_http.py`).
- The Kit setting `/exts/orlandodorival.lm_chat/connectOnStartup` (default `true`) builds
  the agent at startup. The Kit tests turn it off.
- There is no settings screen. Edit the file, then re-enable the extension or restart the CLI.
- If the provider cannot be reached at startup (for example, LM Studio is not running), the
  Kit window opens and its status reads "Not connected: …" with the reason, or with a pointer
  to the Kit log for an unexpected error. The CLI prints the reason and exits with 1.

## Python code in Kit

`run_python` lets the model run Python code inside Omniverse, for what no other tool can do. It is off
by default: the model is not offered it, and it is told to say so, and how to turn it on, when you ask
for something that needs it. In 2.0.0 it was always on; after an update from 2.0.0 it is off until you
turn it on.

To turn it on, set `allow_python_in_kit` to `true` in the settings file, and keep the rest of the file.
If the field is already there, change it. If it is not, add it as the first line, after the `{` and with
a comma at its end, like this:

```text
{"allow_python_in_kit": true,
 ... the rest of your file, as it was
```

If `LM_CHAT_SETTINGS_PATH` is set, the settings file is the one it names. If you have no settings file,
create `.omni_lm_chat/settings.json` in your home folder (on Windows,
`%USERPROFILE%\.omni_lm_chat\settings.json`) with only this. The rest keeps its defaults:

```json
{"schema_version": 2, "allow_python_in_kit": true}
```

In Notepad, choose "All files" when you save it. A file named `settings.json.txt` is not read, and nothing
says so.

Then turn the LM Chat extension off and on in **Window > Extensions**, or restart Kit.

- To turn it off again, set the field to `false` or remove it, and turn the extension off and on, or
  restart Kit, here too. The file is read only then: until you do it, the model still has Python.
- Only `true`, without quotes, turns it on. With any other value, or if the field is in the file twice,
  it stays off, and the Kit log has a warning unless the value is `false`.
- With the value `true` or `false`, a comma that is missing before or after this field, or one too many after
  it, does no harm: the file is read as if it were right, and the Kit log has a warning. LM Chat does not
  change the file, so correct it, because other programs may refuse it.
- With any other error that makes the file invalid JSON, LM Chat does not connect, and the window says so. For
  example, a comma is missing somewhere else, or the value is `True`, as in Python, in place of `true`.
- Each run still asks you first and shows the code. The code has every right of the Kit process, and it
  is not a sandbox. Ctrl+Z does not undo changes that it makes with the USD API directly, nor changes to
  files, settings or the network. See the
  [security model](SECURITY_MODEL.md#run_python-is-trusted-code-not-a-sandbox).
- The CLI reads the same file but ignores this field. It has its own switch,
  [`--enable-run-python`](CLI.md).

## Saved chats in the Kit window

- Saved chats can be filtered by title only; there is no search in message text.
- A turn that you stop is saved if a tool that can change something had started, and otherwise it
  leaves nothing. This includes the turn that closing Kit stops. A turn that a provider error ends
  stays in the open chat and is saved with the next turn that ends well, when you open another chat
  or start a new one, or when Kit closes. It is lost if Kit crashes before that.
- If a chat cannot be saved when you leave it, it stays open until you click "Discard and
  continue" or a save works; closing Kit then tries once more. If the chat's file is locked, it
  saves a separate copy. What is not saved is lost only if nothing can be written, for example on
  a full disk.
- Run one Kit app with LM-Chat per history folder at a time, containers that share the folder
  included. A second one opens the same newest chat. No file is damaged, but:
  - Not protected: the save after each turn that ends well. The last save of the chat wins, so
    turns the other app added are lost, and a chat it deleted comes back.
  - Protected: the save of an unsaved turn when you leave the chat or when Kit closes. If the
    other app changed the chat, your version is saved as a separate chat. If the chat is no longer
    in the history folder, leaving saves it as a new chat, and closing Kit saves nothing, so a
    deleted chat stays deleted. The exception is a damaged chat that was moved to quarantine:
    closing saves it too. When you leave a chat, a notice says what was saved.
