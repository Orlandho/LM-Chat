# LM-Chat

[![CI](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml/badge.svg?branch=develop)](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

LM-Chat is an NVIDIA Omniverse Kit extension (`orlandodorival.lm_chat`, Python) that adds a
chat window to a Kit app. A language model reads the open OpenUSD stage and changes it
through typed tool calls. You approve each change (or opt in to approve stage changes for
the session), and each approved batch is one undo step.

> **Status: 2.0.0 is in development on `develop` and not released yet.** The window runs
> the real agent loop against the provider in your settings. In Kit it is tested end to
> end with a scripted provider; runs against a live model and an install from the release
> ZIP are still pending. See [Status and known limits](#status-and-known-limits). The
> latest published release, v1.2.0, is the old v1 code.

**Reviewers:** start with [docs/REVIEWERS.md](docs/REVIEWERS.md), a 5-minute path through
the code.

## Why it is built this way

- **Ports and adapters.** The core talks to four ports (`ChatProvider`, `SceneGateway`,
  `Tool`, `ApprovalGate`). Kit, HTTP and USD sit behind adapters, so every layer except
  the Kit one is tested on plain Python. The Kit-free `app/` layer (settings, history,
  `build_services`) wires the graph; `kit/` only adds the Kit pieces.
- **Kit only in `kit/`, `pxr` only in `scene/`.** Tests check these import rules on
  every module (`tests/v2/test_import_boundaries.py`, `tests/v2/test_import_isolation.py`).
- **Failures raise.** No status dicts, no "simulated" success when Kit is missing. The
  provider stream reports errors in-band, so a turn always ends with a terminal event.
- **The loop enforces approval, not the prompt.** Every tool declares an effect (READ,
  WRITE or EXTERNAL), and the agent loop asks the user before each WRITE or EXTERNAL call.

The decision record is [ADR-006](docs/architecture/ADR-006-core-v2.md). The layers and
one turn are drawn in [docs/architecture/overview.md](docs/architecture/overview.md).

## What exists today

Implemented on `develop` and covered by pytest or the Kit tests:

- **Streaming chat** over three wire formats: OpenAI-compatible Chat Completions, the
  Anthropic Messages API and the Gemini API (`generateContent`, native). Text and
  reasoning stream to the window; tool calls are shown as they run. The model catalog
  comes from `GET /models`. Reasoning that a provider needs back is replayed: Anthropic
  thinking blocks only after the last user message, and Gemini thought signatures (kept
  in `ToolCall.signature`, and in the exact part they came in on the native adapter).
- **Tool-calling agent loop** (`agent/tool_calling_loop.py`) with separate budgets for
  tool rounds, repairs of invalid calls and calls per round. When the tool-round or
  repair budget runs out, the loop makes one last request without tools, so the user
  still gets an answer.
- **Typed scene tools** (`tools/scene_tools.py`):
  - READ: `scene_snapshot`, `describe_prim` (including the prim's world-space bounding
    box, `PrimDetail.world_bbox`), `find_prims`, `audit_missing_assets` (sublayers,
    references, payloads and asset attributes such as textures that do not resolve, with
    the layer and prim that author each; network paths are counted, never contacted) and
    `get_layer_stack` (layers in strength order, with anonymous, dirty, muted and missing
    flags and the edit target);
  - WRITE: `apply_scene_ops`, a batch of up to 64 ops (`create_prim`, `delete_prims`,
    `set_transform`, `set_attribute`, `bind_material`, `group_prims`, `move_prim`)
    applied all or nothing.
- **Atomic undo in Kit** (`kit/scene_gateway.py`, `kit/undo.py`): each op runs as Kit
  commands (two for `set_transform`, one for the others), all inside one undo group. A
  failing op rolls back the ops before it.
- **`run_python`** (EXTERNAL): runs Python in the Kit process after the user approves the
  exact code. It is not a sandbox. See [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md).
- **MCP client** (`tools/mcp.py`): stdio MCP servers from the settings start with the
  extension and stop when it is disabled or Kit exits. Their tools are EXTERNAL, and
  their output reaches the model inside an untrusted-data envelope.
- **Settings and history** (`app/settings.py`, `app/history.py`): JSON files written
  atomically, owner-only. API keys come from an environment variable first, then the
  file.
- **omni.ui window and approval prompt** (`kit/window.py`, `kit/approval.py`): transcript,
  status, prompt field, Send and Stop. WRITE and EXTERNAL calls open a prompt that shows
  the tool, its effect and a preview.
- **Command-line interface** (`cli/`): the same agent loop on a `.usda` file, without
  Omniverse, with y/N approval prompts in the terminal. See
  [Run without Omniverse: the CLI](#run-without-omniverse-the-cli).
- **MCP server** (`mcp_server/`): the scene tools on a `.usda` file, for Claude Desktop,
  Claude Code or any other MCP client. Read-only unless you allow writes. See
  [Use LM-Chat as an MCP server](#use-lm-chat-as-an-mcp-server).

Paths above are relative to `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`.

**TypeScript agent.** [ts/agent](ts/agent/README.md) is a separate command-line agent with
the same loop design: native streaming and tool calls for OpenAI, Anthropic and Gemini, and
tools from any stdio MCP server. It has its own tests and CI job.

## Supported providers

Three adapters cover six presets (`providers/presets.py`):

| Preset | Adapter | Default base URL |
|---|---|---|
| `lm_studio` | OpenAI-compatible | `http://localhost:1234/v1` |
| `ollama` | OpenAI-compatible | `http://localhost:11434/v1` |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` |
| `gemini` | Gemini API, native (`providers/gemini.py`) | `https://generativelanguage.googleapis.com/v1beta` |
| `gemini_openai` | OpenAI-compatible (Gemini's compatibility endpoint) | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `anthropic` | Anthropic Messages | `https://api.anthropic.com/v1` |

The Gemini key comes from `GEMINI_API_KEY`, else `GOOGLE_API_KEY`, and is sent only in
the `x-goog-api-key` header. The native adapter uses plain aiohttp, not the Google SDK.

All adapters are tested against local HTTP test servers that follow each provider's
documented wire format (`tests/v2/providers/`). No run against a live model is recorded in
this repository yet; `scripts/smoke_gemini.py` runs a three-call live check of the Gemini
adapter when a key is set. Other OpenAI-compatible servers use the same adapter but are
untested.

## Requirements

- An Omniverse Kit app.
  - **Kit 107.3.7:** the Kit test suite passes (62 tests in one Kit process: smoke, saved chats, scene
    gateway, scene editing, Python executor and the end-to-end acceptance test).
  - **Kit 110:** the extension loads (maintainer check). The Kit test suite has not been
    run on it yet.
- Kit extensions it depends on (`config/extension.toml`): `omni.kit.pip_archive` (its
  bundled `aiohttp` is the HTTP client), `omni.kit.uiapp`, `omni.kit.commands`,
  `omni.kit.usd_undo` and `omni.usd`. Nothing is installed into Kit's Python.
- For development: Python 3.11 and the packages in `requirements-test.txt`.

## Install as a Kit extension

Until 2.0.0 is released, install from source:

1. Clone the repository:

   ```bash
   git clone https://github.com/Orlandho/LM-Chat.git
   ```

2. Add the clone's `exts` folder to Kit's extension search folders and enable the
   extension. With command-line arguments, start your Kit app with:

   ```text
   --ext-folder <path-to-clone>/exts --enable orlandodorival.lm_chat
   ```

   You can also add the folder to the `/app/exts/folders` setting, then enable
   `orlandodorival.lm_chat` in **Window > Extensions**. Both ways of adding a folder are
   described in the Kit manual, [Extensions (Advanced)](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/extensions_advanced.html).

3. The **LM-Chat** window opens.

From 2.0.0 on, each GitHub release will attach `orlandodorival.lm_chat-vX.Y.Z.zip`, whose
top folder is `orlandodorival.lm_chat` (`.github/workflows/release.yml`). Extract it into a
folder on the search path.

## Configuration

- At startup the extension reads `~/.omni_lm_chat/settings.json`
  (`default_settings_path` in `app/settings.py`), the same file v1 used. A v2 file looks
  like this (the module docstring of `app/settings.py` has the full schema):

  ```json
  {"schema_version": 2,
   "active_profile": "LM Studio",
   "profiles": [{"name": "LM Studio", "kind": "openai_compat",
                 "base_url": "http://localhost:1234/v1", "default_model": ""}],
   "mcp_servers": [{"name": "files", "command": "my-mcp-server", "args": [], "enabled": true}],
   "budgets": {"max_tool_rounds": 8, "max_repairs": 2}}
  ```

  A v1 file is read too. A missing file gives built-in defaults with LM Studio active.
  Invalid entries are skipped with a warning that names the entry, never a value.
- API keys: each profile can name environment variables in `api_key_env`. The first
  non-empty one wins; the key stored in the file (`api_key`) is the fallback. An empty
  key sends no auth header.
- With no `default_model`, the first model the provider lists is used
  (`choose_model` in `app/compose.py`).
- Settings and history files are written atomically with mode `0o600` in a `0o700`
  directory (`app/_files.py`; best effort on Windows). Chat sessions go to
  `~/.lm_chat/sessions`, or `$LM_CHAT_STORAGE_PATH` when set (`app/history.py`). They
  hold messages only, never API keys or headers. A session file that is not valid JSON
  (v1 files too), or a v2 file that is not a valid session, is moved unchanged to
  `quarantine/` in that folder, and the window names it. v1 chats can be opened, but the
  content of their files is never changed: going on with one saves a copy as a new chat. Set
  `/exts/orlandodorival.lm_chat/saveHistory` to false to keep chats in memory only.
- `repr` hides secrets: `ProviderConfig` leaves out `api_key` and `extra_headers`, and
  `McpServerConfig` shows only how many `args` and `env` entries it has. Provider error
  text is redacted (`providers/_http.py`).
- The Kit setting `/exts/orlandodorival.lm_chat/connectOnStartup` (default `true`) builds
  the agent at startup. The Kit tests turn it off.

## Run without Omniverse: the CLI

The CLI runs the same agent loop as the Kit window on one USD file, with usd-core in place
of Kit. It builds the agent with the same `build_services` (`app/compose.py`); only the
scene gateway (`scene/usd_file.py`), the approval prompt and `run_python` differ.

**Install.** Python 3.11 or later, from a clone, in a virtual environment:

```bash
pip install aiohttp==3.14.5 usd-core==26.11   # or: pip install -r requirements-test.txt
cd exts/orlandodorival.lm_chat                 # or set PYTHONPATH to this folder
```

**Run.** Start a chat (REPL) on a stage, or run scripted turns with `--prompt`:

```bash
python -m orlandodorival.lm_chat.cli --stage ../../examples/stages/gemini_industrial_cell.usda
python -m orlandodorival.lm_chat.cli --stage scene.usda --provider gemini --model <model id> \
    --prompt "Add a 1 m cube named Crate at (0, 0, 0.5)" --approve-writes --save-as out.usda
```

`--help` lists every option. The main ones:

| Option | Effect |
|---|---|
| `--provider NAME`, `--model ID` | Profile (`lm_studio`, `ollama`, `openai`, `anthropic`, `gemini`, `gemini_openai`, `nvidia`, or one from the settings file) and model. Keys come from the environment, as in [Configuration](#configuration). |
| `--settings FILE`, `--no-mcp` | Settings file (default: the one Kit uses); do not start its MCP servers. |
| `--prompt TEXT` | Run this turn and exit instead of the REPL. Repeat it for more turns. |
| `--approve-writes`, `--deny-all` | Approve stage changes without asking, or deny every change. |
| `--save`, `--save-as FILE` | At the end, write the changes back to the stage file, or to another file. |
| `--overwrite` | Let `--save-as` and `/save FILE` replace an existing file. |
| `--enable-run-python` | Offer `run_python`, run in the CLI process. Off by default. |
| `--json` | One JSON object per event on stdout (format in `cli/output.py`). |

**Approvals.** READ tools run without asking. Each WRITE call (`apply_scene_ops`) and each
EXTERNAL call (`run_python`, MCP) shows the tool, its effect and a preview, then asks
`y/N` (`a` approves stage changes for the rest of the session). When stdin is not a
terminal there is nobody to ask, so those calls are denied. `--approve-writes` covers WRITE
calls only: EXTERNAL calls are never approved without a `y` typed in a terminal. Control,
bidirectional and invisible characters in a preview are shown as escapes (`\u202E`).

**Saving and undo.** The stage is opened in memory, and the file is written only when you
ask: `--save`, `--save-as`, or `/save [FILE]` in the REPL. The REPL also has `/undo`, which
reverts the last turn as a whole (every batch it applied, and its messages), and `/help`.
Ctrl-C cancels the running turn; at the prompt it ends the session without saving. Exit
codes: 0 ok, 1 runtime error, 2 usage error, 3 incomplete (a `--prompt` turn used up its tool
round or repair budget, even if the model then answered, or ended with a tool call written as
text instead of an answer), 130 interrupted. A run that ends with 3 still saves the changes
you approved when `--save` or `--save-as` is given.

A save never replaces work by surprise: `--save` refuses if the stage file changed on disk
since it was opened, other existing files need `--overwrite` (in the REPL,
`/save --overwrite FILE`), and a file the stage uses as a sublayer or reference is always
refused. Nothing is saved at the end if a `--prompt` turn failed, if Ctrl-C ended the
session, or if a cancelled turn left changes that you did not undo.

Example (REPL, scripted provider; the model's text will differ):

```text
you> Add a 1 m cube named Crate at (0, 0, 0.5)

[approval] apply_scene_ops (WRITE): changes the stage in memory; the file is written only when you save
  2 scene op(s), applied all or nothing as one undo step:
  ...
Approve? [y]es / [N]o / [a]ll stage changes this session: y
-> apply_scene_ops [write] {"ops": [...]}
<- apply_scene_ops ok: applied 2 op(s) as one undo step...
Added /World/Crate, a 1 m cube at (0, 0, 0.5).

you> /save out.usda
Saved the stage to /path/to/out.usda
```

**For scripts.** `cli/session.py` exposes the same session without argparse:
`open_stage(path)`, `open_session(stage, settings, approval=...)` and `StageSession`
(`ask`, `run_turn`, `undo`, `save`, `export`). An evaluation harness can build on it.

**Limits.**

- Only the stage's root layer is saved. `apply_scene_ops` edits only that layer.
  `run_python` can also change sublayers and referenced layers in memory: `/undo` reverts
  that, and a save warns that those edits were not written (`--save` then exits with 1).
- `--save-as` and `/save FILE` copy asset paths as written. A relative reference breaks if
  the new file is in another folder.
- `run_python` runs in the CLI process with your user's full rights. It is not a sandbox
  and has no timeout (Ctrl-C stops the code and cancels the turn). It sees `stage` (a
  `pxr.Usd.Stage`), not `omni`. A failed or stopped run rolls the stage back. Files the code
  wrote are not rolled back, nor reverted by `/undo`.
- The conversation and the undo steps live only as long as the process.

## Use LM-Chat as an MCP server

`mcp_server/` serves the agent's scene tools for one USD file over the
[Model Context Protocol](https://modelcontextprotocol.io) (stdio). The client brings the
model; no API key or Omniverse is needed. It uses the official
[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk), an optional
dependency that the Kit extension does not have.

**Install and run.** Python 3.11 or later, in a virtual environment:

```bash
pip install mcp==2.4.0 usd-core==26.11   # the mcp-server extra in pyproject.toml
export PYTHONPATH=<path-to-clone>/exts/orlandodorival.lm_chat
python -m orlandodorival.lm_chat.mcp_server --stage scene.usda [--allow-writes] [--save-to out.usda]
```

The client normally starts this command itself. Use absolute paths in its configuration.

**Claude Desktop.** Add the server to `claude_desktop_config.json`
([where it is](https://modelcontextprotocol.io/docs/develop/connect-local-servers)), then
restart the app:

```json
{
  "mcpServers": {
    "lm-chat": {
      "command": "<path-to-venv>/bin/python",
      "args": ["-m", "orlandodorival.lm_chat.mcp_server", "--stage", "<path-to>/scene.usda"],
      "env": {"PYTHONPATH": "<path-to-clone>/exts/orlandodorival.lm_chat"}
    }
  }
}
```

**Claude Code** ([docs](https://code.claude.com/docs/en/mcp)):

```bash
claude mcp add --env PYTHONPATH=<path-to-clone>/exts/orlandodorival.lm_chat --transport stdio lm-chat \
  -- <path-to-venv>/bin/python -m orlandodorival.lm_chat.mcp_server --stage <path-to>/scene.usda
```

On Windows the interpreter is `<path-to-venv>/Scripts/python.exe`.

**Tools.** Names, descriptions and input schemas are the agent's own
(`tools/scene_tools.py`):

| Tool | Listed | `readOnlyHint` | `destructiveHint` | `idempotentHint` | `openWorldHint` |
|---|---|---|---|---|---|
| `scene_snapshot`, `describe_prim`, `find_prims`, `audit_missing_assets`, `get_layer_stack` | always | true | not set | not set | false |
| `apply_scene_ops` | with `--allow-writes` | false | true | false | false |
| `undo_last` | with `--allow-writes` | false | true | false | false |
| `save_stage` | with `--allow-writes` and `--save-to` | false | true | false | false |

`run_python` is never served.

**Results.**

- Every successful result has text and structured content, `{"notice": string, "data": object | null}`,
  described by the tool's `outputSchema`. `data` is null when it would be over 40,000
  characters, and the text is cut at 40,000, to stay under
  [Claude Code's default](https://code.claude.com/docs/en/mcp) of 50,000. Ask for less with
  `max_prims`, `max_depth` or `limit`.
- The text is the agent's readable form, not a copy of the JSON as the specification
  recommends, because it carries the untrusted-data envelope.
- Text read from the file is untrusted. READ results are wrapped in the
  `<untrusted-data>` envelope, and `notice` repeats the warning for clients that show the
  model only the structured part.
- A failed call is a result with `isError: true` and the reason. Only an unknown tool name
  is a protocol error (`-32602`).

**Writes, undo and saving.**

- The client is responsible for asking you before each call. The server only marks which
  tools change the stage. Without `--allow-writes` it refuses them.
- Changes stay in memory. Each `apply_scene_ops` call is all or nothing and is one
  `undo_last` step (the last 50 are kept).
- Only `save_stage` writes a file, and only to `--save-to`, replacing it if it exists. The
  server refuses a `--save-to` that is the `--stage` file or any other file the stage
  names, even one that is missing or not in use (an unselected variant, a value clip).
- The server lists those files in the background, so a slow network share does not delay
  start-up. Until the list is ready `save_stage` answers that the check is still running,
  and it refuses to save if the list cannot be made (a damaged or locked layer, over 5
  minutes), or if a layer that the stage has open was missing when the list was made. The
  other tools work and the changes stay in memory. In those cases each `save_stage` makes the
  list again first: solve the cause and save again.
- That recovery needs the layers the stage has open to be on disk as they were when it
  opened them. If another program has saved one since, saving stays off while the stage has
  that layer open.
- Other changes on disk are not noticed: restart the server if a file that the stage names
  changes, or one that was missing appears. **A restart loses the unsaved changes**, so save
  first, and restart with the saved file as `--stage` and another `--save-to`. With the old
  `--stage`, the next save would replace the file you just saved.
- As with the CLI, only the root layer is saved, and a relative reference breaks if
  `--save-to` is in another folder.

## Safety model in short

- READ tools run without asking. WRITE tools (`apply_scene_ops`) ask; the prompt can
  remember WRITE approvals for the session (off by default). EXTERNAL tools (`run_python`,
  MCP) ask every time.
- A denied call does not run, and the model is told so.
- Each `apply_scene_ops` batch and each `run_python` run is one undo step. A failing batch
  or run is rolled back (only Kit commands; if the rollback itself fails, the model is
  told the stage may be partly changed).
- `run_python` is trusted code with the full rights of the Kit process. Its lint is a
  reading aid, not a security control.
- MCP output and `run_python` output are wrapped as untrusted data. The envelope helps the
  model; it is not a security boundary.
- MCP server processes get only an allowlist of environment variables (such as `PATH`)
  plus the `env` set for them, so provider API keys in Kit's environment do not reach
  them.

Details, budgets and what is not protected: [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md).

## Tests

**pytest and CI.** GitHub Actions (`.github/workflows/test.yml`) runs on every push and pull
request to `develop` and `main`, on Python 3.11: `ruff check`, `ruff format --check`,
`pyright` (strict) and `pytest`, with the real `usd-core` and `aiohttp`. There are no
stand-ins for `omni` or `pxr`. `pytest` runs under a branch-coverage gate of 80% on the
package without `kit/` (which only runs inside Kit) plus `evals/`, and each run uploads its JUnit and
coverage reports as the artifact `test-reports-<commit SHA>`. To run the same locally, in
a virtual environment:

```bash
pip install -r requirements-test.txt
ruff check && ruff format --check && pyright
python -m pytest --cov
```

What each layer is tested by, and what is still manual, is in
[docs/QA_MATRIX.md](docs/QA_MATRIX.md).
Live CLI runs with a local model: [docs/acceptance/cli-lm-studio.md](docs/acceptance/cli-lm-studio.md).

**Kit tests.** `orlandodorival.lm_chat.kit.tests` need a Kit SDK, which GitHub runners do
not have. Run them locally in a windowless Kit process:

```powershell
./scripts/run_kit_tests.ps1 -KitExe <kit-sdk>/kit.exe [-PortableRoot <scratch dir>] [-TestFilter <name>]
```

The script refuses a portable root inside `%LOCALAPPDATA%\ov`, so it never writes to Kit's
shared extension cache.

## Evaluations

`evals/` runs the real agent on USD stages and scores the stage it leaves behind: twelve
scenarios (questions, edits, an ambiguous request, prompt injection, a denied approval, a
tool error), with tool-call validity, latency, tokens and cost per run. There is no LLM
judge. Live runs are recorded, and CI replays the recordings without network or keys.

```bash
python -m evals run --provider lm_studio
```

<!-- evals:begin -->
_No live run yet: results are pending._
<!-- evals:end -->

Method, metrics and limits: [evals/README.md](evals/README.md).

## Status and known limits

Still to do before 2.0.0 (tracked in `docs/QA_MATRIX.md`):

- **Runs against a live model** in Kit, and the demo recording. The end-to-end Kit test
  (`kit/tests/test_acceptance.py`) uses a scripted provider with the real loop,
  `KitSceneGateway` and approval gate; it opens no network connection.
- **Install from the release ZIP** in a clean Kit app.
- **Evaluation results.** The harness is ready; no model has been run through it yet.

If the provider cannot be reached at startup (for example, LM Studio is not running),
the window opens and its status reads "Not connected: …" with the reason, or with a
pointer to the Kit log for an unexpected error.

Known limits of the 2.0.0 design:

- No provider or model picker and no settings UI: edit the settings file, then re-enable
  the extension. The model is the profile's default, or else the first one the provider
  lists.
- Saved chats can be filtered by title only; there is no search in message text. A turn
  that is stopped is not saved. One that a provider error ends stays in the open chat and
  is saved with the next turn that ends well, when you open another chat or start a new
  one, or when Kit closes; it is lost if Kit crashes before that. If a chat cannot be saved
  when you leave it, it stays open until you click "Discard and continue" or a save works;
  closing Kit then tries once more. If the chat's file is locked, it saves a separate copy;
  what is not saved is lost only if nothing can be written, for example on a full disk.
- Run one Kit app with LM-Chat per history folder at a time. A second one opens the same
  newest chat.
  - Not protected: the save after each turn that ends well. The last save of the chat wins,
    so turns the other app added are lost, and a chat it deleted comes back.
  - Protected: the save of an unsaved turn when you leave the chat (open another or start a
    new one) or when Kit closes. If the other app changed the chat, your version is saved
    as a separate chat. If the chat is no longer in the history folder, leaving saves it as
    a new chat, and closing Kit saves nothing, so a deleted chat stays deleted. The
    exception is a damaged chat that was moved to quarantine: closing saves it too. When you leave a chat, a notice says what was saved.
- `run_python` has no timeout: an endless loop blocks Kit's main thread. Direct USD API
  edits in it bypass Kit's undo stack.
- `tool_timeout_s` only interrupts tools that await (MCP). Scene tools and `run_python`
  run synchronously on the main thread.
- MCP uses the stdio transport only.
- The Kit tests run locally only, not on GitHub.

## Documentation

- [docs/REVIEWERS.md](docs/REVIEWERS.md): a 5-minute path for reviewers.
- [docs/architecture/overview.md](docs/architecture/overview.md): layers, data flow, one turn.
- [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md): trust model.
- [docs/QA_MATRIX.md](docs/QA_MATRIX.md): what is tested, where, and what is pending.
- [docs/architecture/ADR-006-core-v2.md](docs/architecture/ADR-006-core-v2.md): the v2 decision.
- [docs/architecture/03_ADR_LOG.md](docs/architecture/03_ADR_LOG.md): decision log.
- [docs/CHANGELOG.md](docs/CHANGELOG.md): changes per version.
- [AGENTS.md](AGENTS.md): contribution and release rules.

## License

Apache-2.0. See [LICENSE](LICENSE).
