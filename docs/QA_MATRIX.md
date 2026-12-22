# QA matrix (v2)

What is tested, where it runs and how far it is done. Checked against `develop` at
81d02f2 (2026-12-15). Paths are relative to the repository root.

Where it runs:

- **CI**: GitHub Actions, `pytest` on plain Python 3.11 (`.github/workflows/test.yml`).
- **Kit**: local Kit 107.3.7 with `scripts/run_kit_tests.ps1` (needs a Kit SDK and a desktop;
  not run by CI).
- **Manual**: by a person, with a real model or a real install.

| Area | Runs in | Tests | Status |
|---|---|---|---|
| Domain contracts and import boundaries | CI | `tests/v2/test_contracts.py`, `test_import_boundaries.py`, `test_import_isolation.py` | Done |
| Providers: OpenAI-compatible, Anthropic and native Gemini wire formats | CI | `tests/v2/providers/` (against a local fake HTTP server, not the real APIs), including `tool_choice`, Anthropic thinking replay after the last user message and Gemini thought signatures. `test_gemini.py`: text streaming, single and parallel function calls, function-response round trip, schema conversion, thought-signature round trip, safety block, 429, mid-stream cancel, malformed chunks | Done |
| Agent loop and budgets (rounds, repairs, timeouts, cancel) | CI | `tests/v2/agent/test_tool_calling_loop.py` | Done |
| Tools and approval | CI + Kit | CI: `tests/v2/tools/test_scene_tools.py`, `test_run_python.py` (fake scene and executor), approval gate in `tests/v2/agent/`. Kit: approval prompt in `kit/tests/test_smoke.py` | Done |
| Scene gateway with usd-core | CI | `tests/v2/scene/` (real `usd-core`). `test_usd_reparent.py` has the scene of TC-EDT-003: moving and grouping keep world transforms and what points to the prims | Done |
| Scene gateway in Kit | Kit | `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests/test_scene_gateway.py` (14 tests) | Done, passes locally; not in CI |
| Scene editing in Kit (TC-EDT-001, TC-EDT-003, TC-EDT-004) | Kit | `.../kit/tests/test_editing.py` (5 tests), through the `apply_scene_ops` tool, each batch one undo step: create five kinds of light and change every intensity without moving or adding any; move prims from a transformed parent to a Scope, and group them, with the same world transform; edit 10 objects and undo them at once; `set_transform` is local to the parent | Done, passes locally; not in CI |
| Python executor in Kit | Kit | `.../kit/tests/test_python_executor.py` (5 tests) | Done, passes locally; not in CI |
| MCP client | CI | `tests/v2/tools/test_mcp.py` (stdio fake server: handshake, tools, child environment allowlist, shutdown and kill by PID; no real MCP server, not run inside Kit) | Done |
| Storage (settings, chat history, atomic files) | CI | `tests/v2/app/test_settings.py` (v1 and v2 files, API key from the environment first), `test_history.py` (quarantine, scan), `test_sessions.py` (save, restore, open, new, delete, corrupt and unreadable files, v1 files never changed, no size limit, no API keys in files; the save at exit or before leaving a chat when the file is unchanged, changed, rewritten with the same size and time, deleted, locked or damaged), `test_files.py` (atomic writes, lone surrogates, locked files, abandoned temporary files) | Done |
| Saved chats in the window | Kit | `.../kit/tests/test_history.py` (24 tests, temporary history folder: save and restore after a reload, list, open, filter, new chat, delete with confirm, refused while a turn runs, quarantine notice, no API key in the file, lone surrogates, failed render, provider error not saved by itself and not lost when leaving the chat or closing, leaving or closing after another app changed, deleted or quarantined the chat, no folder path in a failed write, failed save: a double-click never discards, the separate button does, any other action withdraws it) | Done, passes locally; not in CI |
| Composition (`build_services`) | CI | `tests/v2/app/test_compose.py` (scripted provider, fake scene) | Done |
| CLI (no Omniverse) | CI | `tests/v2/cli/` (real `usd-core` and loop, scripted provider): stage file isolation and saving, approval policies (y/N, no terminal = denied, `--approve-writes`, `--deny-all`), hidden characters in previews, undo and rollback of every layer, crate files, overwrite protection, one undo per turn, Ctrl-C (SIGINT raised inside the test process, through `main`; not a real console), `--json`, `run_python` only when enabled, and `python -m` against a local HTTP server | Done. No live-model run yet (see the row below) |
| MCP server | CI | `tests/v2/mcp_server/` (the SDK's own client, real `usd-core`): tool list and annotations, each READ tool, writes refused by default, undo, save targets, error results, untrusted text, and `python -m` over stdio: both protocol eras, protocol-only stdout with USD debug output on, Ctrl-Break (Windows) or SIGINT, client disconnect | Done. Not yet tried in Claude Desktop or Claude Code |
| UI smoke (window, approval prompt, stop, shutdown) | Kit | `.../kit/tests/test_smoke.py` (10 tests; real loop, scripted provider, recording tools) | Done, passes locally; not in CI |
| End-to-end acceptance with a scripted provider | Kit | `.../kit/tests/test_acceptance.py` (4 tests): `DefaultServiceFactory` builds the real graph (`ToolCallingAgentLoop`, `KitSceneGateway`, `KitPythonExecutor`, `KitApprovalGate`) with a scripted provider; approved and denied `apply_scene_ops` and `run_python`, each approved call one undo step | Done, passes locally; not in CI |
| Evaluation harness (`evals/`) | CI | `tests/v2/evals/` (scripted models, real `usd-core` and loop, record and replay over local HTTP, wrong runs that must fail and other correct runs that must pass, credential scan of cassettes and reports), then a replay of the committed cassettes (skipped while there are none) | Harness done. No cassettes or results yet: they need a live provider (LMCHAT-41) |
| Live model runs (real providers, real scenes) | Manual | none | Pending (LMCHAT-24 / LMCHAT-27) |
| Release ZIP install in a clean Kit | Manual | none | Pending (LMCHAT-24 / LMCHAT-27) |

Kit suite on Kit 107.3.7: 27 tests (smoke 8, scene gateway 10, Python executor 5,
acceptance 4), all passed in one Kit process (maintainer run, 2026-12-15). Kit 110: the
extension loads; the suite has not been run on it.

CI at 81d02f2: 635 pytest tests passed; branch coverage of the core 92.2%.

## Coverage and reports

- CI measures branch coverage of `evals/` and the whole package except `kit/` and test modules, and fails
  under 80% (`[tool.coverage.*]` in `pyproject.toml`). `kit/` only runs inside Kit, so it is
  covered by the Kit rows above and not by this number.
- Each CI run uploads the artifact `test-reports-<commit SHA>` with `junit.xml` and
  `coverage.xml`. For a release, link the artifact of the release commit.
- Run it locally: `python -m pytest --cov --junitxml=junit.xml`.
