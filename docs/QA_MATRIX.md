# QA matrix (v2)

What is tested, where it runs and how far it is done. Checked against `develop` at
97362c1 (2026-12-15). Paths are relative to the repository root.

Where it runs:

- **CI**: GitHub Actions, `pytest` on plain Python 3.11 (`.github/workflows/test.yml`).
- **Kit**: local Kit 107.3.7 with `scripts/run_kit_tests.ps1` (needs a Kit SDK and a desktop;
  not run by CI).
- **Manual**: by a person, with a real model or a real install.

| Area | Runs in | Tests | Status |
|---|---|---|---|
| Domain contracts and import boundaries | CI | `tests/v2/test_contracts.py`, `test_import_boundaries.py`, `test_import_isolation.py` | Done |
| Providers: OpenAI-compatible and Anthropic wire formats | CI | `tests/v2/providers/` (against a local fake HTTP server, not the real APIs) | Done |
| Agent loop and budgets (rounds, repairs, timeouts, cancel) | CI | `tests/v2/agent/test_tool_calling_loop.py` | Done |
| Tools and approval | CI + Kit | CI: `tests/v2/tools/test_scene_tools.py`, `test_run_python.py` (fake scene and executor), approval gate in `tests/v2/agent/`. Kit: approval prompt in `kit/tests/test_smoke.py` | Done |
| Scene gateway with usd-core | CI | `tests/v2/scene/` (real `usd-core`) | Done |
| Scene gateway in Kit | Kit | `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests/test_scene_gateway.py` (10 tests) | Done, passes locally; not in CI |
| Python executor in Kit | Kit | `.../kit/tests/test_python_executor.py` (5 tests) | Done, passes locally; not in CI |
| MCP client | CI | `tests/v2/tools/test_mcp.py` (stdio fake server; no real MCP server, not run inside Kit) | Done |
| Storage (chat history, settings) | none | none | Gap: `kit/history_store.py` and `kit/settings.py` are stubs on `develop`; no tests |
| UI smoke (window, approval prompt, stop, shutdown) | Kit | `.../kit/tests/test_smoke.py` (8 tests) | Done, passes locally; not in CI |
| End-to-end acceptance with a scripted provider | Kit | `.../kit/tests/test_smoke.py` runs a scripted provider through the window, but with a relay loop and recording tools, not the real `ToolCallingAgentLoop` and scene tools | Partial; no end-to-end test with the real loop yet |
| Live model runs (real providers, real scenes) | Manual | none | Pending (LMCHAT-24 / LMCHAT-27) |
| Release ZIP install in a clean Kit | Manual | none | Pending (LMCHAT-24 / LMCHAT-27) |

Local Kit run on 2026-12-14: 23 tests plus the startup check, all passed.

## Coverage and reports

- CI measures branch coverage of the whole package except `kit/` and test modules, and fails
  under 80% (`[tool.coverage.*]` in `pyproject.toml`). `kit/` only runs inside Kit, so it is
  covered by the Kit rows above and not by this number.
- Each CI run uploads the artifact `test-reports-<commit SHA>` with `junit.xml` and
  `coverage.xml`. For a release, link the artifact of the release commit.
- Run it locally: `python -m pytest --cov --junitxml=junit.xml`.
