# For reviewers: LM-Chat 2.0 in five minutes

LM-Chat is an Omniverse Kit extension in which a language model edits the open OpenUSD
stage through typed, user-approved tool calls. The same core also runs as a command-line tool
and as an MCP server, and a separate TypeScript agent can drive that server. Version 2.0 is a
rewrite. This page is the short path through it. Package paths are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`, unless they start with `tests/`, `ts/`,
`evals/` or `scripts/`.

## 1. Read (2 minutes)

1. [README](../README.md): each capability with its code and its proof, the
   [live runs](../README.md#live-runs), and what is not done.
2. [architecture/overview.md](architecture/overview.md): the layers, the data flow and
   one turn, as two diagrams.
3. [SECURITY_MODEL.md](SECURITY_MODEL.md): tool effects, approval, `run_python` (not a
   sandbox), untrusted MCP output, budgets.
4. Optional: [ADR-006](architecture/ADR-006-core-v2.md), the decision record, including
   the problems found in v1 and the rejected alternatives.

## 2. Files that show the key decisions (2 minutes)

| Decision | Where to look |
|---|---|
| Contracts first: frozen values, one stream event union, ports as Protocols | `domain/events.py`, `providers/base.py`, `scene/gateway.py`, `tools/base.py`, `agent/loop.py` |
| Layering enforced by tests, not by convention | `tests/v2/test_import_boundaries.py`, `tests/v2/test_import_isolation.py` |
| One piece asks for approval and runs a tool, for the chat and for the MCP server; neither holds a tool | `agent/tool_executor.py`, `tests/v2/agent/test_tool_executor.py` |
| The loop enforces budgets; every turn that is not cancelled ends with `TurnFinished`, and when the tool-round or repair budget runs out, one last request asks for an answer | `agent/tool_calling_loop.py` (module docstring, `_run_calls`, `_TurnState`) |
| Untrusted output is enveloped and escaped | `wrap_untrusted` in `agent/untrusted.py` |
| All-or-nothing scene batches as one undo step, with rollback | `kit/undo.py`, `kit/scene_gateway.py` (module docstrings explain Kit command quirks) |
| LM Chat runs the logic of a scene itself: reactions are data and run without a question, and a program runs only after a yes to its exact code; Stop throws away what they changed | `scene/usd_logic.py`, `scene/scene_player.py`, `scene/programs.py`, `kit/_playback.py` |
| `run_python` asks before each run, is offered only where somebody can answer, and is documented as trusted code, not a sandbox | `app/compose.py`, `tools/run_python.py`, `kit/python_executor.py` |
| Provider streams never raise; failures become one `StreamError` | `providers/_http.py`, `providers/openai_compat.py`, `providers/anthropic.py`, `providers/gemini.py` |
| Adapters cite the provider's documentation for what they do | docstrings of `providers/anthropic.py`, `ts/agent/src/providers/openai.ts` |
| MCP client without the SDK, and why | module docstring of `tools/mcp.py` |
| MCP server on the official SDK, outside Kit: one tool registry for the agent and for MCP clients, read-only by default | `mcp_server/server.py`, `tools/recording.py`, `tests/v2/mcp_server/` |
| MCP server for the stage open in Omniverse, on aiohttp: another AI asks, and only the user's click on that question makes the change, in time and on the same stage | `live_server/calls.py`, `live_server/questions.py`, `live_server/host.py`, `tests/v2/live_server/` |
| TypeScript agent: three official SDKs behind one event stream, and the same loop design | `ts/agent/src/types.ts`, `ts/agent/src/loop.ts`, `ts/agent/src/providers/` |
| The two languages tested together: the TypeScript agent edits a USD file through the Python MCP server | `ts/agent/tests/lm-chat-server.e2e.ts` |
| Evaluation on the final USD stage, without an LLM judge; wrong runs must fail and other correct runs must pass | `evals/checks.py`, `evals/scenarios/`, `tests/v2/evals/test_scenarios.py` |
| Kit-free composition: settings in, a running loop out; secrets from the environment first | `app/compose.py`, `app/settings.py` |
| Connecting again by itself: what is tried again and what never is, and no process or client left at any moment | `app/connection.py`, `tests/v2/app/test_connection.py` |
| One `IExt`, start-up in a task, shutdown and exit order, MCP servers killed by PID and handle | `kit/extension.py`, `tools/_mcp_rpc.py` |
| End-to-end test in Kit: scripted provider, real loop, scene gateway and approval | `kit/tests/test_acceptance.py` |

## 3. Run the tests (1 minute to start)

- pytest on plain Python 3.11, with the real `usd-core` and no stand-ins for `omni` or
  `pxr`:

  ```bash
  pip install -r requirements-test.txt
  ruff check && ruff format --check && pyright
  python -m pytest --cov
  ```

- The TypeScript agent, with Node 26.13 or later. The second command also needs the Python
  packages above:

  ```bash
  cd ts/agent && npm ci --ignore-scripts
  npm run check
  npm run test:e2e
  ```

- GitHub Actions runs both on every pull request (`.github/workflows/test.yml`), pytest on Linux
  (x64 and ARM64), Windows and macOS. On Linux x64 there is an 80% coverage gate, branches
  included, on `evals/` and the package without `kit/`, and 85% of lines on the TypeScript
  agent. Each run keeps the JUnit and coverage reports of pytest as the
  artifact `test-reports-<commit SHA>`.
- Kit tests, locally with a Kit SDK (GitHub runners have none). On Linux, `scripts/run_kit_tests.sh --kit
  <kit-sdk>/kit` is the same, not tried with a real Kit yet:

  ```powershell
  ./scripts/run_kit_tests.ps1 -KitExe <kit-sdk>/kit.exe
  ```

  They run in one Kit process and cover the extension start and shutdown, the window and
  approval prompt, saved chats, scene editing with undo and rollback, the Python executor, and
  an end-to-end turn with a scripted provider. The last result is in the README, under
  [Test counts](../README.md#test-counts).

[QA_MATRIX.md](QA_MATRIX.md) maps each area to its tests and lists what is still manual.

## Intentionally out of scope for 2.0

- **Isolation for `run_python`.** It runs in the Kit process with full rights, behind a per-call approval.
  From 2.2 on it is on by default
  ([why, and what that costs](SECURITY_MODEL.md#why-python-is-on-by-default-and-what-that-costs)). A separate
  process would need a remote stage API (ADR-006).
- **Official provider SDKs, an agent framework and the `mcp` Python SDK inside Kit.** Three
  wire formats over Kit's bundled aiohttp are enough. The SDKs would risk version conflicts
  with packages Kit bundles (ADR-006), and the `mcp` SDK does conflict with them
  (`tools/mcp.py` docstring). Outside Kit, `mcp_server/` uses the `mcp` SDK and the TypeScript
  agent uses the providers' SDKs.
- **Several Kit extensions** (core, UI, MCP). One package with tested layers instead.
- **Settings screen, provider or model picker.** Not in 2.0 and 2.1: edit the settings file. From 2.2 on, the window
  [has them](CONFIGURATION.md#the-settings-panel).
- **Kit tests in GitHub CI.** Runners have no Kit SDK.
- **v1 features** not carried over: the v1 terminal CLI (v2 has its own, `cli/`, on the
  same agent loop), execution and turbo modes, cluster and VRAM management, the AST
  allowlist "sandbox".
- Not part of the extension: `scripts/demo_industrial_cell.py` and `examples/stages/`
  are a standalone scene script and its sample stage. The extension does not use them.

## Not done yet

- A successful live call to OpenAI.
- Install from the release ZIP in a full Kit app. It was checked in a clean Kit SDK.
- A person at the keyboard in Kit: all input was scripted. The ten functional scenarios ran with one
  local model, and the seven that depend on the model also with [Gemini](acceptance/gemini.md#in-kit). Claude has
  run in Kit only for the frame-time measurement, and in Claude Code to ask for changes in the open stage.
- The frame-time target in the viewport during an edit. At Kit's default limit, Kit alone misses it too:
  [record](acceptance/kit-claude.md).
