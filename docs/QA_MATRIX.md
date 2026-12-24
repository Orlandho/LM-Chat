# QA matrix (v2)

What is tested, where it runs and how far it is done. Checked against `develop` at
dbea9b0 (2026-12-24), the code of 2.0.2. Paths are relative to the
repository root.

Where it runs:

- **CI**: GitHub Actions (`.github/workflows/test.yml`): `pytest` on plain Python 3.11, on Linux
  (x64 and ARM64), Windows and macOS (Apple silicon), and `vitest` on Node 26 for the TypeScript
  agent, on Linux x64. The tests of the code that runs inside Kit, except `kit/`, also run with the
  Python, USD and aiohttp versions of Kit 107.3.7 and 110.4.2, on Linux x64.
- **Kit**: local Kit 107.3.7, 110.4.1 and 110.4.2 on Windows with `scripts/run_kit_tests.ps1` (needs a Kit SDK
  and a desktop; not run by CI). `scripts/run_kit_tests.sh` is for Linux, without a display. Nobody has run it
  with a real Kit yet.
- **Manual**: outside the automated suites, with a real model or a real install. The input may be scripted.

| Area | Runs in | Tests | Status |
|---|---|---|---|
| Domain contracts and import boundaries | CI | `tests/v2/test_contracts.py`, `test_import_boundaries.py`, `test_import_isolation.py` | Done |
| Providers: OpenAI-compatible, Anthropic and native Gemini wire formats | CI | `tests/v2/providers/` (against a local fake HTTP server, not the real APIs), including `tool_choice`, Anthropic thinking replay after the last user message and Gemini thought signatures. `test_gemini.py`: text streaming, single and parallel function calls, function-response round trip, schema conversion, thought-signature round trip, safety block, 429, mid-stream cancel, malformed chunks. `test_replayed_arguments.py`: broken tool arguments go back empty. `test_retry_hints.py`: the wait a server asks for. `test_proxy.py`: the proxy of the environment, with a real local proxy: forwarded requests, tunnels, `NO_PROXY`, this machine never through it, and no credentials in errors, logs or `repr` | Done. Live: the OpenAI-compatible adapter with LM Studio (see the CLI row), and the Anthropic adapter with three Claude models in the evaluation ([results](../README.md#evaluation-results)). Gemini: not yet |
| Agent loop and budgets (rounds, repairs, timeouts, cancel) | CI | `tests/v2/agent/test_tool_calling_loop.py`, `test_final_round.py` (the last request of a turn whose budget ran out), `test_retry.py` (temporary server errors), `test_conversation.py` (what a request carries of a chat that is too long or has a refused turn). `tests/v2/providers/test_turns_that_go_wrong.py`: the turns after one that did not fit, was refused, stopped or cut, with the real adapters against a local HTTP server. `test_full_window.py`, there too: an answer that fills the context window against one that reaches an output limit, and the turns after each, with a server that counts tokens as LM Studio does | Done. A full window with LM Studio itself: not yet |
| Tools and approval | CI + Kit | CI: `tests/v2/tools/test_scene_tools.py`, `test_run_python.py` (fake scene and executor), approval gate in `tests/v2/agent/`. `tests/v2/agent/test_tool_executor.py`: the piece that asks and runs, attempts to run a call without its approval, and the time limit to answer, with a gate that answers late, fails late, swallows the cancellation or blocks the event loop. `test_session_approval.py`: what the opt-in for the session and the rule for no window approve. Kit: approval prompt in `kit/tests/test_smoke.py`, which also closes when the time to answer runs out | Done. The Kit test of the time limit has not run in Kit yet |
| Prompt injection and approval bypass | CI | `tests/v2/security/`: a scripted model that obeys every injected instruction, with hostile text in scenes, tool results and an MCP server; forged or hidden text in approval prompts; what an MCP server's environment holds; budgets. `test_no_window.py`, with the settings file, `ChatController`, `build_services` and a real stage: with nobody to ask, a change is refused at once and the chat goes on; the rule that approves edits runs no code, no MCP tool and no edit of a Script Node's code; a document that asks for another rule; an approval after the time limit | Done. Says nothing about how often a real model obeys |
| Scene gateway with usd-core | CI | `tests/v2/scene/` (real `usd-core`). `test_usd_reparent.py` has the scene of TC-EDT-003: moving and grouping keep world transforms and what points to the prims. `test_usd_retarget.py` has the six lists that can name a moved prim (inherits, specializes, references, payloads, relationship targets and attribute connections), also in variants and sublayers. `test_usd_loops.py`, also with the USD of each Kit: a move after which a `specializes` leads back to its own prim is refused, because USD may never finish it | Done |
| Scene gateway in Kit | Kit | `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests/test_scene_gateway.py` (23 tests) | Done, passes locally; not in CI. The test of a move that makes a loop has not run in Kit yet |
| Scene editing in Kit (TC-EDT-001, TC-EDT-003, TC-EDT-004) | Kit | `.../kit/tests/test_editing.py` (5 tests), through the `apply_scene_ops` tool, each batch one undo step: create five kinds of light and change every intensity without moving or adding any; move prims from a transformed parent to a Scope, and group them, with the same world transform; edit 10 objects and undo them at once; `set_transform` is local to the parent | Done, passes locally; not in CI |
| Python executor in Kit | Kit | `.../kit/tests/test_python_executor.py` (7 tests) | Done, passes locally; not in CI |
| MCP client | CI | `tests/v2/tools/test_mcp.py` (stdio fake server: handshake, tools, child environment allowlist, one time limit for the whole start, shutdown and kill by PID, cancelled start; on Linux and macOS, the children of a server end with it when it ends by itself, is closed or is killed). `test_mcp_recovery.py`, there too, with a simulated clock: a server that goes down five times in a day, one that always crashes, one that is not there at start and appears later, what an hour of tries starts and logs, a call that is never sent twice, and closing or killing during a try. Inside Kit, one run with LM-Chat's own MCP server: [acceptance/kit-lm-studio.md](acceptance/kit-lm-studio.md) | Done. Not tried with other people's servers |
| Storage (settings, chat history, atomic files) | CI | `tests/v2/app/test_settings.py` (v1 and v2 files, API key from the environment first, Python in Kit off unless the file says `true`, with or without the comma next to it, changes without a window refused unless the file says exactly `approve-writes`), `test_environment.py` (provider, address, model and the rule for no window from variables, their order, and no home folder), `test_history.py` (quarantine, scan), `test_sessions.py` (save, restore, open, new, delete, corrupt and unreadable files, v1 files never changed, no size limit, no API keys in files; the save at exit or before leaving a chat when the file is unchanged, changed, rewritten with the same size and time, deleted, locked or damaged; a save after a turn that fails, and no home folder), `test_files.py` (atomic writes, lone surrogates, locked files, abandoned temporary files, two containers that write the same file at once) | Done |
| Chat logic of the window (`app/chat.py`) | CI | `tests/v2/app/test_chat.py` (the real loop, session manager and files; a scripted model and tools, and a view that records what the window would show): send, what cannot be sent, Stop before and after a change, a turn that a provider error or a bug ends, connecting again, the save after each turn and one that fails, restore, open, new, delete and refresh, what is refused while a turn runs, the offer to discard and what withdraws it, a chat that another app changed, deleted or quarantined, closing with and without a running turn, the approval for the session shown and withdrawn, a view that raises, no view, and chat history off | Done |
| Saved chats in the window | Kit | `.../kit/tests/test_history.py` (33 tests, temporary history folder: save and restore after a reload, list, open, filter, new chat, delete with confirm, refused while a turn runs, quarantine notice, no API key in the file, lone surrogates, failed render, provider error not saved by itself and not lost when leaving the chat or closing, leaving or closing after another app changed, deleted or quarantined the chat, no folder path in a failed write, failed save: a double-click never discards, the separate button does, any other action withdraws it, a turn stopped after a change is saved, also by closing, and a notice says that it did not finish when the chat is opened again, a change that cannot be shown does not end its turn, a declined turn says so after a reload, a save that breaks does not make a good turn a failed one, and with no home folder the window works and says that chats are not saved) | Done, passes locally; not in CI. The tests added for 2.1 have not run in Kit yet |
| Composition (`build_services`) | CI | `tests/v2/app/test_compose.py` (scripted provider, fake scene; `run_python` neither offered nor named in the request by default, and an old chat that used it goes on; with no gate the rule of the settings decides, and with one it does nothing) | Done |
| CLI (no Omniverse) | CI | `tests/v2/cli/` (real `usd-core` and loop, scripted provider): stage file isolation and saving, approval policies (y/N, no terminal = denied, `--approve-writes`, `--deny-all`), hidden characters in previews, undo and rollback of every layer, crate files, overwrite protection, one undo per turn, Ctrl-C (SIGINT raised inside the test process, through `main`; not a real console), SIGTERM and SIGHUP in the middle of a turn, sent to a real process on Linux and macOS, `--json`, `run_python` only when enabled, exit codes, and `python -m` against a local HTTP server, also as a user with no home folder on a read-only disk, configured with variables only. Undo: `test_undo_random.py` compares the text of every layer after random operations, edits by code, failed batches, saves and undo in any order, in text and crate files (24 seeds; `LM_CHAT_UNDO_SEEDS=1000` runs more), `test_undo_history.py` what a step keeps and what happens when code changes a layer in unexpected ways, `test_undo_limit.py` the memory limit | Done. Live runs with a local model: [acceptance/cli-lm-studio.md](acceptance/cli-lm-studio.md) |
| MCP server | CI | `tests/v2/mcp_server/` (the SDK's own client, real `usd-core`): tool list and annotations, each READ tool, writes refused by default, undo, save targets, error results, untrusted text, the memory limit of undo, and `python -m` over stdio: both protocol eras, protocol-only stdout with USD debug output on, Ctrl-Break (Windows) or SIGINT, client disconnect; what each way to end does with unsaved changes, with and without `--save-on-exit`, and on Linux and macOS SIGTERM and SIGHUP. `scripts/measure_undo.py` measures the time and memory of changes to a large file; its figures are in [MCP_SERVER.md](MCP_SERVER.md) | Done. Used live from the TypeScript agent. Not yet tried in Claude Desktop or Claude Code |
| Python package and Docker image | CI | `tests/test_package.py`, on every system: the wheel has every module except those of `kit/`, the version of the extension and the pins of the tests; every module works without `kit/`; the source package builds the same wheel; installed in a folder, `lmchat` and `lmchat-mcp` name themselves in the help and in errors, and read, change and save a scene. The job `package`, on Linux x64 and ARM64: `tests/check_commands.py` uses both commands on a clean Ubuntu 24.04, where the wheel was installed with `pipx`, and in the image, with a read-only disk and a user it does not know; SIGTERM ends a container by itself | Done. By hand, with containers on x64 (LMCHAT-102): an MCP client on another host over SSH, the systemd units of [LINUX_SERVER.md](LINUX_SERVER.md), and `pytest` on Python 3.12, 3.13 and 3.14 |
| TypeScript agent | CI | `ts/agent/tests/`: the three provider adapters on streams written by hand from each API's documentation, the Anthropic one also on the real streams recorded for the evaluation (`anthropic-recorded.test.ts`), loop and budgets, approval, CLI, and an MCP client against a real stdio server | Done |
| TypeScript agent with LM-Chat's MCP server | CI | `ts/agent/tests/lm-chat-server.e2e.ts`: the built agent and the Python server as processes, with a scripted model in each provider's format; approved, denied and undone edits, and the saved USD file read with `usd-core` | Done |
| UI smoke (window, approval prompt, stop, shutdown) | Kit | `.../kit/tests/test_smoke.py` (22 tests; real loop, scripted provider, recording tools) | Done, passes locally; not in CI. The test of the time limit to answer has not run in Kit yet |
| End-to-end acceptance with a scripted provider | Kit | `.../kit/tests/test_acceptance.py` (9 tests): `DefaultServiceFactory` builds the real graph (`ToolCallingAgentLoop`, `KitSceneGateway`, `KitPythonExecutor`, `KitApprovalGate`) with a scripted provider; approved and denied `apply_scene_ops` and `run_python`, each approved call one undo step; `run_python` off by default | Done, passes locally; not in CI |
| Start without a window | CI + Kit | CI: `tests/v2/test_kit_window_setting.py` (each value of the setting in an app with and without an interface), `tests/v2/app/test_log_view.py` (the real controller, graph and USD stage with a scripted model and no window: a read, an edit that is refused, and what the log says and does not say), `test_import_boundaries.py` (loading the extension does not import `omni.ui`), `tests/test_omniverse_extension_layout.py` (what only the window needs is optional). Kit: `.../kit/tests/test_no_window.py` (3 tests: with the window turned off, a read and a refused edit, and closing in the middle of a turn; and with no `omni.ui`), and the `startup` test of the manifest, whose process has no interface | CI: done. Not run in Kit yet, nor in an app without an interface |
| Evaluation harness (`evals/`) | CI | `tests/v2/evals/` (scripted models, real `usd-core` and loop, record and replay over local HTTP, wrong runs that must fail and other correct runs that must pass, credential scan of cassettes and reports), then a strict replay of the committed cassettes: a changed prompt, tool or stage fails until they are recorded again | Done: 144 cassettes, four models (LMCHAT-41) |
| Live runs with real models, outside Kit | Manual | CLI with a local model: [acceptance/cli-lm-studio.md](acceptance/cli-lm-studio.md). TypeScript agent with Claude and a local model, through the MCP server: [ts/agent/README.md](../ts/agent/README.md#live-edit-runs). Evaluation harness with Claude and a local model: [results](../README.md#evaluation-results) | Partly done. No successful call to OpenAI or Gemini |
| Live runs with real models in Kit | Manual | The window with a local model, eleven scenarios with scripted input: [acceptance/kit-lm-studio.md](acceptance/kit-lm-studio.md). Frame time with Claude, in a visible window: [acceptance/kit-claude.md](acceptance/kit-claude.md) | Partly done: ten of ten functional scenarios with the local model, without a visible window. Frame time: the update loop passes; the viewport misses the target, 60 frames per second at the 95th percentile, during an edit and for some seconds after it, at Kit's default limit with and without LM-Chat |
| Scripts that run the Kit tests | CI | `tests/test_run_kit_tests.py`, with a program that prints what Kit prints: the same launch from both scripts; a failed test, an empty run, fewer tests than `kit/tests/` has and a crash all fail, also with the results of an older run in the folder; Kit's own data folders are refused. Only for Linux: the time limit and Ctrl+C end Kit and its children. `run_kit_tests.ps1` is tested on Windows, with PowerShell 5.1 and 7, and on Linux where there is PowerShell | Done, without a real Kit |
| Release ZIP install in a clean Kit | Manual | See below | Done on the bare Kit SDK 107.3.7; loads on 110.4.1 and 110.4.2. Not tried in a full Kit app |

Kit suite: 95 tests (saved chats 31, scene gateway 22, smoke 21, acceptance 9, Python executor 7,
scene editing 5). On the maintainer's machine at commit dbea9b0 (2026-12-24), all passed on Kit 110.4.1 and
110.4.2. On 107.3.7, 94 passed and one was skipped: it needs the limit of undo steps that newer Kit versions
have.

Also at dbea9b0, by hand:

- The usual ZIP and the one for Windows open in a clean Kit SDK 110.4.2, show version 2.0.2 and leave no errors in
  the log. The one for Linux was built, not opened.
- On 110.4.2, with LM Studio and a local model (`gemma-4-12b-qat`), a test MCP server with a tool whose schema has
  no `properties` works: the model answers, asks for approval and runs the tool. Before, LM Studio refused every
  message.
- The CLI on Windows, with the same model, saved an approved edit to a `.usda` and to a `.usdc` file. Both open
  with the new prim and all the others.

And at aaf6a8f (2026-12-23), whose code in `kit/` is the same, on 110.4.2: a chat with that model, an approved
edit, its undo and a call to an MCP server worked, and closing Kit left no server running. With an undo limit of
20 steps, a failed edit left the stage as it was, and LM Chat said so.

Release ZIP of 2.0.1: built from a1b7b9e with the steps of `release.yml` (106 entries, one root folder) and
used in Kit SDK 107.3.7 with a new portable root and no other copy of the extension, without a visible
window. It shows version 2.0.1. A chat with a local model, an approved edit and its undo, and turning the
extension off and on gave no errors. With a settings file that lacks the comma next to
`allow_python_in_kit`, the window was ready, the log named the comma, `run_python` asked for approval, and
the file did not change.

Release ZIP of 2.0.0: built from 3b62291 with the steps of `release.yml` (104 entries, one root folder) and used in
Kit SDK 107.3.7 with a new portable root and no other copy of the extension. One start, a chat with a
scripted server, an approved edit and its undo, a camera turned with the angles that `describe_prim`
shows, disable and enable twice, and a hot reload gave no errors. The window was not visible
(`--no-window`), and `omni.kit.uiapp`, which that SDK does not include, came from a local cache and not
from NVIDIA's registry. GitHub builds the published ZIP again, so its SHA-256 is another one.

Page in **Window > Extensions** of the same SDK, at 3b62291, with the extension folder added as a user
search path: searching for `lm chat` gave one result, and its title, icon, page, preview image and
changelog were shown. The copy in NVIDIA's registry has not been checked with version 2.

[CI at dbea9b0](https://github.com/Orlandho/LM-Chat/actions/runs/51485727379): 3,195 pytest tests
passed and 1 was skipped, with 96.6% coverage; on Windows, 3,193 passed and 3 were skipped (POSIX
file permissions); 178 vitest tests passed and 1 was skipped, with 96.7% of lines; 26 end-to-end
tests passed.

On Windows, on the maintainer's machine, at 5b080a2, before the last changes of 2.0.0,
`test_mcp.py`, whose tests start and stop real processes, was run 50 times in a row and passed
every time.

## Coverage and reports

- CI measures branch coverage of `evals/` and the whole package except `kit/` and test modules, and fails
  under 80% (`[tool.coverage.*]` in `pyproject.toml`). `kit/` only runs inside Kit, so it is
  covered by the Kit rows above and not by this number.
- Each CI run uploads the artifact `test-reports-<commit SHA>` with `junit.xml` and
  `coverage.xml`. For a release, link the artifact of the release commit.
- Run it locally: `python -m pytest --cov --junitxml=junit.xml`.
