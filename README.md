# LM-Chat

[![CI](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml/badge.svg?branch=develop)](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

LM-Chat is an NVIDIA Omniverse Kit extension (`orlandodorival.lm_chat`, Python) that adds a
chat window to a Kit app. A language model reads the open OpenUSD stage and changes it
through typed tool calls. You approve each change (or opt in to approve stage changes for
the session), and each approved batch is one undo step.

> **Status: 2.0.0 is in development on `develop`.** The v2 core, its tests and the Kit
> window are merged. Connecting the window to a real model in Kit (settings loading,
> history storage, MCP start-up from settings) is in progress for 2.0.0. Until it lands,
> the window opens but reports "Not connected". See [Status and known limits](#status-and-known-limits).
> The latest published release, v1.2.0, is the old v1 code.

**Reviewers:** start with [docs/REVIEWERS.md](docs/REVIEWERS.md), a 5-minute path through
the code.

## Why it is built this way

- **Ports and adapters.** The core talks to four ports (`ChatProvider`, `SceneGateway`,
  `Tool`, `ApprovalGate`). Kit, HTTP and USD sit behind adapters, so every layer except
  the Kit one is tested on plain Python.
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

- **Streaming chat** over two wire formats: OpenAI-compatible Chat Completions and the
  Anthropic Messages API. Text and reasoning stream to the window; tool calls are shown
  as they run. The model catalog comes from `GET /models`.
- **Tool-calling agent loop** (`agent/tool_calling_loop.py`) with separate budgets for
  tool rounds, repairs of invalid calls and calls per round. When the tool-round or
  repair budget runs out, the loop makes one last request without tools, so the user
  still gets an answer.
- **Typed scene tools** (`tools/scene_tools.py`):
  - READ: `scene_snapshot`, `describe_prim`, `find_prims`;
  - WRITE: `apply_scene_ops`, a batch of up to 64 ops (`create_prim`, `delete_prims`,
    `set_transform`, `set_attribute`, `bind_material`, `group_prims`, `move_prim`)
    applied all or nothing.
- **Atomic undo in Kit** (`kit/scene_gateway.py`, `kit/undo.py`): each op runs as Kit
  commands (two for `set_transform`, one for the others), all inside one undo group. A
  failing op rolls back the ops before it.
- **`run_python`** (EXTERNAL): runs Python in the Kit process after the user approves the
  exact code. It is not a sandbox. See [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md).
- **MCP client** (`tools/mcp.py`): stdio MCP servers as EXTERNAL tools. Their output
  reaches the model inside an untrusted-data envelope.
- **omni.ui window and approval prompt** (`kit/window.py`, `kit/approval.py`): transcript,
  status, prompt field, Send and Stop. WRITE and EXTERNAL calls open a prompt that shows
  the tool, its effect and a preview.

Paths above are relative to `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`.

## Supported providers

Two adapters cover five presets (`providers/presets.py`):

| Preset | Adapter | Default base URL |
|---|---|---|
| `lm_studio` | OpenAI-compatible | `http://localhost:1234/v1` |
| `ollama` | OpenAI-compatible | `http://localhost:11434/v1` |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` |
| `gemini` | OpenAI-compatible (Gemini's compatibility endpoint) | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `anthropic` | Anthropic Messages | `https://api.anthropic.com/v1` |

Both adapters are tested against local HTTP test servers that follow each provider's
documented wire format (`tests/v2/providers/`). No run against a live model is recorded in
this repository yet. Other OpenAI-compatible servers use the same adapter but are untested.

## Requirements

- An Omniverse Kit app.
  - **Kit 107.3.7:** the Kit test suite passes (smoke, scene gateway, Python executor).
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

- At startup the extension reads `~/.omni_lm_chat/settings.json` (`SETTINGS_PATH` in
  `kit/extension.py`), the same file v1 used: provider profiles, the active profile, MCP
  servers and agent budgets (`AppSettings` in `kit/settings.py`).
- The store that parses this file is in progress for 2.0.0 (pull request #163, open). In
  #163 each provider profile names its API key environment variables (`api_key_env`);
  the first non-empty one wins, and the key stored in the file is the fallback. The file
  format will be documented here when #163 is merged.
- An empty `api_key` sends no auth header (`ProviderConfig` in `providers/base.py`).
- `ProviderConfig.api_key`, `ProviderConfig.extra_headers` and `McpServerConfig.env` are
  excluded from `repr`, and provider error text is redacted (`providers/_http.py`).
- The Kit setting `/exts/orlandodorival.lm_chat/connectOnStartup` (default `true`) builds
  the agent at startup. The Kit tests turn it off.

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

Details, budgets and what is not protected: [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md).

## Tests

**pytest and CI.** GitHub Actions (`.github/workflows/test.yml`) runs on every push and pull
request to `develop` and `main`, on Python 3.11: `ruff check`, `ruff format --check`,
`pyright` (strict) and `pytest`, with the real `usd-core` and `aiohttp`. There are no
stand-ins for `omni` or `pxr`. To run the same locally, in a virtual environment:

```bash
pip install -r requirements-test.txt
ruff check && ruff format --check && pyright
python -m pytest
```

**Kit tests.** `orlandodorival.lm_chat.kit.tests` need a Kit SDK, which GitHub runners do
not have. Run them locally in a windowless Kit process:

```powershell
./scripts/run_kit_tests.ps1 -KitExe <kit-sdk>/kit.exe [-PortableRoot <scratch dir>] [-TestFilter <name>]
```

The script refuses a portable root inside `%LOCALAPPDATA%\ov`, so it never writes to Kit's
shared extension cache.

## Status and known limits

In progress for 2.0.0:

- **Real wiring in Kit.** `SettingsStore.load` (`kit/settings.py`) still raises
  `NotImplementedError`, so the default service factory fails at startup and the window
  shows "Not connected: startup failed". `HistoryStore` (`kit/history_store.py`) is not
  implemented or used yet. The Kit smoke tests connect a fake agent graph instead. Pull
  request #163 (open) adds the settings and history stores and runs the real agent loop
  in the window.
- **Chat history** lives in memory only; it is not saved between sessions.
- **MCP servers** can only be configured through the settings file, which is not read yet.
- **End-to-end acceptance** in Kit with a live model, and the demo recording, are not done.

Known limits of the 2.0.0 design:

- No provider or model picker and no settings UI. The model is the profile's default,
  or else the first one the provider lists (`DefaultServiceFactory.choose_model`).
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
- [docs/architecture/ADR-006-core-v2.md](docs/architecture/ADR-006-core-v2.md): the v2 decision.
- [docs/architecture/03_ADR_LOG.md](docs/architecture/03_ADR_LOG.md): decision log.
- [docs/CHANGELOG.md](docs/CHANGELOG.md): changes per version.
- [AGENTS.md](AGENTS.md): contribution and release rules.

## License

Apache-2.0. See [LICENSE](LICENSE).
