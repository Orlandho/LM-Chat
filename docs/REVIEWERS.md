# For reviewers: LM-Chat 2.0 in five minutes

LM-Chat is an Omniverse Kit extension in which a language model edits the open OpenUSD
stage through typed, user-approved tool calls. Version 2.0 is a rewrite. This page is the
short path through it. Package paths are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`.

## Demo

> Placeholder: a short recording in real Kit (load the extension, chat with a local
> model, approve a scene change, undo it) will be added here. It has not been recorded
> yet.

## 1. Read (2 minutes)

1. [README](../README.md): what exists today and what does not.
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
| The loop enforces approval and budgets; every turn that is not cancelled ends with `TurnFinished`, and an exhausted tool-round or repair budget still gets a final answer | `agent/tool_calling_loop.py` (module docstring, `_prepare`, `_TurnState`) |
| Untrusted output is enveloped and escaped | `wrap_untrusted` in `agent/tool_calling_loop.py` |
| All-or-nothing scene batches as one undo step, with rollback | `kit/undo.py`, `kit/scene_gateway.py` (module docstrings explain Kit command quirks) |
| `run_python` is documented as trusted code, not a sandbox | `tools/run_python.py`, `kit/python_executor.py` |
| Provider streams never raise; failures become one `StreamError` | `providers/_http.py`, `providers/openai_compat.py`, `providers/anthropic.py` |
| MCP client without the SDK, and why | module docstring of `tools/mcp.py` |
| MCP server on the official SDK, outside Kit: one tool registry for the agent and for MCP clients, read-only by default | `mcp_server/server.py`, `mcp_server/recording.py`, `tests/v2/mcp_server/` |
| Kit-free composition: settings in, a running loop out; secrets from the environment first | `app/compose.py`, `app/settings.py` |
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

  The same checks run in GitHub Actions on every pull request
  (`.github/workflows/test.yml`), with an 80% branch-coverage gate on the package
  without `kit/`. Each run keeps its JUnit and coverage reports as the artifact
  `test-reports-<commit SHA>`.
- Kit tests, locally with a Kit SDK (GitHub runners have none):

  ```powershell
  ./scripts/run_kit_tests.ps1 -KitExe <kit-sdk>/kit.exe
  ```

  On Kit 107.3.7 the 27 tests pass in one Kit process. They cover the extension start
  and shutdown, the window and approval prompt, the Kit scene gateway with undo and
  rollback, the Python executor, and an end-to-end turn with a scripted provider.

[QA_MATRIX.md](QA_MATRIX.md) maps each area to its tests and lists what is still manual.

## Intentionally out of scope for 2.0

- **Isolation for `run_python`.** It runs in the Kit process with full rights, behind a
  per-call approval. A separate process would need a remote stage API (ADR-006).
- **Official provider SDKs, an agent framework, the `mcp` Python SDK inside Kit** (only the
  separate `mcp_server/` process uses it). Two wire formats
  over Kit's bundled aiohttp are enough. The SDKs would risk version conflicts with
  packages Kit bundles (ADR-006), and the `mcp` SDK does conflict with them (`tools/mcp.py`
  docstring).
- **Several Kit extensions** (core, UI, MCP). One package with tested layers instead.
- **Settings UI, provider or model picker, session browser.** Not in 2.0.
- **Kit tests in GitHub CI.** Runners have no Kit SDK.
- **v1 features** not carried over: the v1 terminal CLI (v2 has its own, `cli/`, on the
  same agent loop), execution and turbo modes, cluster and VRAM management, the AST
  allowlist "sandbox".
- Not part of the extension: `scripts/demo_industrial_cell.py` and `examples/stages/`
  are a standalone scene script and its sample stage. The extension does not use them.

## Not done yet for 2.0.0

- Runs against a live model in Kit, and the demo above.
- Install from the release ZIP in a clean Kit app.
- The window does not save conversations yet; `app/history.py` is ready but not used by
  it.
