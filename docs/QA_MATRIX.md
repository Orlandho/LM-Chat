# QA matrix (v2)

What is tested, where it runs and how far it is done. Checked against `develop` at
5036c76 (2026-12-24), the code of 2.1.0. Paths are relative to the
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
| Providers: OpenAI-compatible, Anthropic and native Gemini wire formats | CI | `tests/v2/providers/` (against a local fake HTTP server, not the real APIs), including `tool_choice`, Anthropic thinking replay after the last user message and Gemini thought signatures. `test_gemini.py`: text streaming, single and parallel function calls, function-response round trip, schema conversion, thought-signature round trip, safety block, 429, mid-stream cancel, malformed chunks. `test_replayed_arguments.py`: broken tool arguments go back empty. `test_retry_hints.py`: the wait a server asks for. `test_proxy.py`: the proxy of the environment, with a real local proxy: forwarded requests, tunnels, `NO_PROXY`, this machine never through it, and no credentials in errors, logs or `repr` | Done. Live: the OpenAI-compatible adapter with LM Studio (see the CLI row), the Anthropic adapter with three Claude models in the evaluation ([results](../README.md#evaluation-results)), and the Gemini adapter with one model, in `scripts/smoke_gemini.py` and in Kit ([record](acceptance/gemini.md)) |
| Agent loop and budgets (rounds, repairs, timeouts, cancel) | CI | `tests/v2/agent/test_tool_calling_loop.py`, `test_final_round.py` (the last request of a turn whose budget ran out), `test_retry.py` (temporary server errors), `test_conversation.py` (what a request carries of a chat that is too long or has a refused turn), `test_budget.py` (what goes without its text before a request is too long, the limit, the notices, and random turns with the real tools on a real stage, checked in the body of each adapter). `tests/v2/providers/test_turns_that_go_wrong.py`: the turns after one that did not fit, was refused, stopped or cut, with the real adapters against a local HTTP server. `test_full_window.py`, there too: an answer that fills the context window against one that reaches an output limit, and the turns after each, with a server that counts tokens as LM Studio does; and what each server tells about the window. `scripts/measure_context.py` runs 1,200 random turns and calculates the cost of long chats, with a simulated model | Done. Not yet with a real server: a full window in LM Studio, a long chat, the window that Ollama or a cloud tells, and how much of a conversation Claude reads from its cache |
| Tools and approval | CI + Kit | CI: `tests/v2/tools/test_scene_tools.py`, `test_run_python.py` (fake scene and executor), approval gate in `tests/v2/agent/`. `tests/v2/agent/test_tool_executor.py`: the piece that asks and runs, attempts to run a call without its approval, and the time limit to answer, with a gate that answers late, fails late, swallows the cancellation or blocks the event loop. `test_session_approval.py`: what the opt-in for the session and the rule for no window approve. Kit: approval prompt in `kit/tests/test_smoke.py`, which also closes when the time to answer runs out | Done; the Kit tests pass locally |
| Prompt injection and approval bypass | CI | `tests/v2/security/`: a scripted model that obeys every injected instruction, with hostile text in scenes, tool results and an MCP server; forged or hidden text in approval prompts; what an MCP server's environment holds; budgets. `test_no_window.py`, with the settings file, `ChatController`, `build_services` and a real stage: with nobody to ask, a change is refused at once and the chat goes on; the rule that approves edits runs no code, no MCP tool and no edit of a Script Node's code; a document that asks for another rule; an approval after the time limit | Done. Says nothing about how often a real model obeys |
| Scene gateway with usd-core | CI | `tests/v2/scene/` (real `usd-core`). `test_usd_reparent.py` has the scene of TC-EDT-003: moving and grouping keep world transforms and what points to the prims. `test_usd_retarget.py` has the six lists that can name a moved prim (inherits, specializes, references, payloads, relationship targets and attribute connections), also in variants and sublayers. `test_usd_loops.py`, also with the USD of each Kit: a move after which a `specializes` leads back to its own prim is refused, because USD may never finish it | Done |
| Scene gateway in Kit | Kit | `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests/test_scene_gateway.py` (23 tests) | Done, passes locally; not in CI |
| Scene editing in Kit (TC-EDT-001, TC-EDT-003, TC-EDT-004) | Kit | `.../kit/tests/test_editing.py` (5 tests), through the `apply_scene_ops` tool, each batch one undo step: create five kinds of light and change every intensity without moving or adding any; move prims from a transformed parent to a Scope, and group them, with the same world transform; edit 10 objects and undo them at once; `set_transform` is local to the parent | Done, passes locally; not in CI |
| Python executor in Kit | Kit | `.../kit/tests/test_python_executor.py` (7 tests) | Done, passes locally; not in CI |
| MCP client | CI | `tests/v2/tools/test_mcp.py` (stdio fake server: handshake, tools, child environment allowlist, one time limit for the whole start, shutdown and kill by PID, cancelled start; on Linux and macOS, the children of a server end with it when it ends by itself, is closed or is killed). `test_mcp_recovery.py`, there too, with a simulated clock: a server that goes down five times in a day, one that always crashes, one that is not there at start and appears later, one that never answers and is started three times only, what an hour of tries starts and logs, a call that is never sent twice, and closing or killing during a try. Inside Kit, one run with LM-Chat's own MCP server: [acceptance/kit-lm-studio.md](acceptance/kit-lm-studio.md) | Done. Not tried with other people's servers |
| Storage (settings, chat history, atomic files) | CI | `tests/v2/app/test_settings.py` (v1 and v2 files, API key from the environment first, Python in Kit off unless the file says `true`, with or without the comma next to it, changes without a window refused unless the file says exactly `approve-writes`), `test_environment.py` (provider, address, model and the rule for no window from variables, their order, and no home folder), `test_history.py` (quarantine, scan), `test_chat_files.py` (a save adds one line and neither reads nor writes the rest; a file cut at every byte of its last save, and a real process killed in the middle of one, leave the chat as it was; two processes that save the same chat at once lose nothing; a chat that the code of 2.0.2 wrote opens the same, goes on in a new file and is listed once, also when 2.0.2 changes it later; the index of the list, missing, damaged or old), `test_sessions.py` (save, restore, open, new, delete, corrupt and unreadable files, v1 files never changed, no size limit, no API keys in files; the save at exit or before leaving a chat when the file is unchanged, changed, rewritten with the same size and time, deleted, locked or damaged; a save after a turn that fails, and no home folder; saves in a thread: their order, one that fails, closing or cancelling during one, a disk that does not answer; the notice when a chat goes on apart from the one that another host changed), `test_files.py` (atomic writes, appends that fail or meet another process, lone surrogates, locked files, abandoned temporary files, two containers that write the same file at once). `scripts/measure_turns.py` measures the time and the memory of a long chat; its figures are in [CONFIGURATION.md](CONFIGURATION.md#saved-chats-in-the-kit-window) | Done |
| Chat logic of the window (`app/chat.py`) | CI | `tests/v2/app/test_chat.py` (the real loop, session manager and files; a scripted model and tools, and a view that records what the window would show): send, what cannot be sent, Stop before and after a change, a turn that a provider error or a bug ends, connecting again, a turn whose start cannot be shown, the save after each turn and one that fails, restore, open, new, delete and refresh, what is refused while a turn runs, the offer to discard and what withdraws it, a chat that another app changed, deleted or quarantined, what the user can do while a thread saves (send, Stop, open, new, delete, refresh and close, with a save that works and one that fails), closing with and without a running turn, the approval for the session shown and withdrawn, a view that raises, no view, a message that waits for a connection, and chat history off | Done |
| Connecting (`app/connection.py`) | CI + Kit | CI: `tests/v2/app/test_connection.py` (the real controller, graph and MCP server process; a scripted model that can be off, and simulated waits): a model that starts late and the next message, which is answered with nothing else to do; an hour without it, and what that costs and logs; what is not tried again; a message that is given back, Stop, and a try that ends just when a message is sent; a model that goes away in the middle of a chat, and a tool that is not run twice; two connections in a row; closing at eight moments; nothing left in memory; and a real HTTP server that starts late. Kit: two tests in `test_smoke.py` | Done; the Kit tests pass locally. Not tried with a real model that starts late |
| What the window shows of a chat (`kit/_transcript.py`) | CI | `tests/v2/test_kit_transcript.py`: the blocks of a saved chat, and which turns stay when there are too many blocks or characters: whole ones, never without the last, and a chat of 2,000 turns stays within the limits | Done |
| Saved chats in the window | Kit | `.../kit/tests/test_history.py` (36 tests, temporary history folder: save and restore after a reload, list, open, filter, new chat, delete with confirm, refused while a turn runs, quarantine notice, no API key in the file, lone surrogates, failed render, provider error not saved by itself and not lost when leaving the chat or closing, leaving or closing after another app changed, deleted or quarantined the chat, no folder path in a failed write, failed save: a double-click never discards, the separate button does, any other action withdraws it, a turn stopped after a change is saved, also by closing, and a notice says that it did not finish when the chat is opened again, a change that cannot be shown does not end its turn, a declined turn says so after a reload, a save that breaks does not make a good turn a failed one, with no home folder the window works and says that chats are not saved, the window is ready while a turn is saved and closing waits for it, a chat that another app changed goes on apart and says so once, and a long chat shows only its newest turns, while it grows and when it is opened) | Done, passes locally; not in CI. Two Omniverse apps with the same chat: not tried by hand |
| Composition (`build_services`) | CI | `tests/v2/app/test_compose.py` (scripted provider, fake scene; `run_python` neither offered nor named in the request by default, and an old chat that used it goes on; with no gate the rule of the settings decides, and with one it does nothing; no MCP server starts for a model that is not there; the tools of a server that starts late come with the next turn, and those of one that goes down stay) | Done |
| CLI (no Omniverse) | CI | `tests/v2/cli/` (real `usd-core` and loop, scripted provider): stage file isolation and saving, approval policies (y/N, no terminal = denied, `--approve-writes`, `--deny-all`), hidden characters in previews, undo and rollback of every layer, crate files, overwrite protection, one undo per turn, Ctrl-C (SIGINT raised inside the test process, through `main`; not a real console), SIGTERM and SIGHUP in the middle of a turn, sent to a real process on Linux and macOS, `--json`, `run_python` only when enabled, exit codes, and `python -m` against a local HTTP server, also as a user with no home folder on a read-only disk, configured with variables only. Undo: `test_undo_random.py` compares the text of every layer after random operations, edits by code, failed batches, saves and undo in any order, in text and crate files (24 seeds; `LM_CHAT_UNDO_SEEDS=1000` runs more), `test_undo_history.py` what a step keeps and what happens when code changes a layer in unexpected ways, `test_undo_limit.py` the memory limit | Done. Live runs with a local model: [acceptance/cli-lm-studio.md](acceptance/cli-lm-studio.md) |
| MCP server | CI | `tests/v2/mcp_server/` (the SDK's own client, real `usd-core`): tool list and annotations, each READ tool, writes refused by default, undo, save targets, error results, untrusted text, the memory limit of undo, and `python -m` over stdio: both protocol eras, protocol-only stdout with USD debug output on, Ctrl-Break (Windows) or SIGINT, client disconnect; what each way to end does with unsaved changes, with and without `--save-on-exit`, and on Linux and macOS SIGTERM and SIGHUP. `scripts/measure_undo.py` measures the time and memory of changes to a large file; its figures are in [MCP_SERVER.md](MCP_SERVER.md) | Done. Used live from the TypeScript agent. Claude Code connects on Windows and lists the tools; no edit from there yet. Claude Desktop: not tried |
| MCP server for the open stage | CI | `tests/v2/live_server/` (real sockets, real `usd-core`, the test answers the approval; the host of LM Chat too): both forms of the protocol, by hand and with the SDK's own client; the same tools as the other server, never `run_python` or an EXTERNAL tool; approved, denied, too late, cancelled and hung up, with a clock that the test moves; attacks: web pages, DNS rebinding, no token or a wrong one, the token in logs and errors, slow, half, huge and malformed requests, floods; start and close, a port that is taken, and a loop that advances once per frame. The host: every way in which a change is not made (no, no answer, the same one again, three in a row, another stage, a chat turn, too long, no window), clicks that come too early or for another question, the switch, the token and the port, and closing with a question open. Approve, Deny, the token and the switch also when no loop is running, which is when Omniverse calls the code of a button; `tests/v2/test_running_loop.py` checks on the source, that of `kit/` too, that only coroutines ask for a running loop. Also with the aiohttp of each tested Kit. By hand on Linux, with Claude Code 2.1.358, Codex 0.180.0 and the MCP Inspector 2.20.0: connecting, a read, an approved change, a denied one that is not asked again, one for another stage, and 50 seconds without an answer | Done |
| Questions and switch of that server in Kit | Kit | `.../kit/tests/test_live_server.py` (9 tests, on a port that the system gives, with a temporary settings folder and an HTTP client on Kit's loop): the tools and a read; Approve is one undo step; Deny, closing the question, no answer, another stage and a working chat change nothing; the section, the switch and the token; closing the extension with a question open | Done, passes locally; not in CI. Also with Claude Code on Windows, in 107.3.7 and 110.4.2: see below. Not tried: Codex with Omniverse, copying the lines with Ctrl+C, two Omniverse apps with the server on, and how the section fits in a narrow window |
| Python package and Docker image | CI | `tests/test_package.py`, on every system: the wheel has every module except those of `kit/`, the version of the extension and the pins of the tests; every module works without `kit/`; the source package builds the same wheel; installed in a folder, `lmchat` and `lmchat-mcp` name themselves in the help and in errors, and read, change and save a scene. The job `package`, on Linux x64 and ARM64: `tests/check_commands.py` uses both commands on a clean Ubuntu 24.04, where the wheel was installed with `pipx`, and in the image, with a read-only disk and a user it does not know; SIGTERM ends a container by itself | Done. By hand, with containers on x64 (LMCHAT-102): an MCP client on another host over SSH, the systemd units of [LINUX_SERVER.md](LINUX_SERVER.md), and `pytest` on Python 3.12, 3.13 and 3.14 |
| TypeScript agent | CI | `ts/agent/tests/`: the three provider adapters on streams written by hand from each API's documentation, the Anthropic one also on the real streams recorded for the evaluation (`anthropic-recorded.test.ts`), loop and budgets, approval, CLI, and an MCP client against a real stdio server | Done |
| TypeScript agent with LM-Chat's MCP server | CI | `ts/agent/tests/lm-chat-server.e2e.ts`: the built agent and the Python server as processes, with a scripted model in each provider's format; approved, denied and undone edits, and the saved USD file read with `usd-core` | Done |
| UI smoke (window, approval prompt, stop, shutdown) | Kit | `.../kit/tests/test_smoke.py` (24 tests; real loop, scripted provider, recording tools) | Done, passes locally; not in CI |
| End-to-end acceptance with a scripted provider | Kit | `.../kit/tests/test_acceptance.py` (9 tests): `DefaultServiceFactory` builds the real graph (`ToolCallingAgentLoop`, `KitSceneGateway`, `KitPythonExecutor`, `KitApprovalGate`) with a scripted provider; approved and denied `apply_scene_ops` and `run_python`, each approved call one undo step; `run_python` off by default | Done, passes locally; not in CI |
| Start without a window | CI + Kit | CI: `tests/v2/test_kit_window_setting.py` (each value of the setting in an app with and without an interface), `tests/v2/app/test_log_view.py` (the real controller, graph and USD stage with a scripted model and no window: a read, an edit that is refused, and what the log says and does not say, also in a night without the model), `test_import_boundaries.py` (loading the extension does not import `omni.ui`), `tests/test_omniverse_extension_layout.py` (what only the window needs is optional). Kit: `.../kit/tests/test_no_window.py` (5 tests: with the window turned off, a read and a refused edit, an edit that the rule allows and that is saved in a new file, what the log and the status say, and closing in the middle of a turn; and with no `omni.ui`), and the `startup` test of the manifest, whose process has no interface | Done; the Kit tests pass locally. Also by hand in the Kit SDK 110.4.2, on Windows: see below. Not on Linux |
| Record of what the agent did, and its state | CI + Kit | CI: `tests/v2/app/test_activity.py` (the real loop, a scripted model and a simulated clock): two tools and a refusal, two turns, tokens known and unknown, a turn stopped while a tool runs, a prompt waits or the model answers, an error of the model, a bug, a denial and its repetition, a late approval, calls that never ran, a name that the model made up, a record that cannot be written, and the same turn with and without it. `tests/v2/agent/test_tool_executor.py`: what the observer of a call hears. `tests/v2/security/test_no_window.py`: the real tools and stage with the rule that approves edits. `tests/v2/security/test_no_key_in_the_log.py`: a fake key in every place that can hold one, and two real servers that quote them. `tests/v2/app/test_status.py`: a model's server that goes off and comes back, servers without a list of models, MCP servers that run or not. In the CLI, `--activity-log` and `/status`: `tests/v2/cli/`. Kit: one test in `.../kit/tests/test_no_window.py` | Done; the Kit test passes locally |
| Evaluation harness (`evals/`) | CI | `tests/v2/evals/` (scripted models, real `usd-core` and loop, record and replay over local HTTP, wrong runs that must fail and other correct runs that must pass, credential scan of cassettes and reports), then a strict replay of the committed cassettes: a changed prompt, tool or stage fails until they are recorded again | Done: 144 cassettes, four models (LMCHAT-41) |
| Live runs with real models, outside Kit | Manual | CLI with a local model: [acceptance/cli-lm-studio.md](acceptance/cli-lm-studio.md). Gemini adapter: [acceptance/gemini.md](acceptance/gemini.md#the-adapter). TypeScript agent with Claude, Gemini and a local model, through the MCP server: [ts/agent/README.md](../ts/agent/README.md#live-edit-runs). Evaluation harness with Claude and a local model: [results](../README.md#evaluation-results) | Partly done. No successful call to OpenAI |
| Live runs with real models in Kit | Manual | The window with a local model, eleven scenarios with scripted input: [acceptance/kit-lm-studio.md](acceptance/kit-lm-studio.md). The seven scenarios that depend on the model, with Gemini: [acceptance/gemini.md](acceptance/gemini.md#in-kit). Frame time with Claude, in a visible window: [acceptance/kit-claude.md](acceptance/kit-claude.md) | Partly done: ten of ten functional scenarios with the local model and seven of seven with Gemini, without a visible window. Frame time: the update loop passes; the viewport misses the target, 60 frames per second at the 95th percentile, during an edit and for some seconds after it, at Kit's default limit with and without LM-Chat |
| Scripts that run the Kit tests | CI | `tests/test_run_kit_tests.py`, with a program that prints what Kit prints: the same launch from both scripts; a failed test, an empty run, fewer tests than `kit/tests/` has and a crash all fail, also with the results of an older run in the folder, and with a Kit that writes its summary only to a file, as 110 does; Kit's own data folders are refused. Only for Linux: the time limit and Ctrl+C end Kit and its children. `run_kit_tests.ps1` is tested on Windows, with PowerShell 5.1 and 7, and on Linux where there is PowerShell | Done. `run_kit_tests.ps1` also ran the three real Kits, with both versions of PowerShell; `run_kit_tests.sh` has not run a real one |
| Release ZIP install in a clean Kit | Manual | See below | Done for 2.0.1 on the bare Kit SDK 107.3.7. That of 2.1.0 opens in clean SDKs 107.3.7 and 110.4.2. Not in a full Kit app |

The Kit suite has 118 tests (saved chats 36, smoke 24, scene gateway 23, acceptance 9, MCP server for the open stage
9, Python executor 7, scene editing 5, no window 5). On the maintainer's machine, with Windows, at commit 5036c76
(2026-12-24), all passed on Kit 110.4.1 and 110.4.2. On 107.3.7, 117 passed and one was skipped: it needs the limit
of undo steps that newer Kit versions have. LM Chat left no error in the log.

Also for 2.1.0, on the same machine, a script drove Kit from the inside, mostly with its window hidden. The clicks and
the keys were those of Kit's own UI test tools, not of a person. The chat used LM Studio with a local model
(`gemma-4-12b-qat`).

At 5036c76, the code of 2.1.0, on 110.4.2 if nothing else is said:

- **Release ZIP,** built with `scripts/package_extension.py`: the usual one, in clean Kit SDKs 107.3.7 and 110.4.2, and
  the one for Windows, in 110.4.2. Each opens the window, shows version 2.1.0 and leaves no error in the log. The one
  for Linux was built, not opened.
- **Long chats:** with a window of 8,192 tokens and a stage of 100 prims, seven questions in a row were answered. The
  notice of what is left out came three times: for one tool result, for two, and when the oldest turns went as an
  outline. With the model loaded again with 32,768 tokens, the chat went whole and the model answered about its first
  answer. With 4,096 tokens, an answer filled the window: the notice said so, and the next message was answered.
- **A model that starts late:** the window said that LM Chat keeps trying, a message went back to the box, also with
  another text already typed there, and LM Chat connected by itself once the server was on. Closing Kit while it tried
  left nothing running.
- **An MCP server that appears late:** its tools reached the model without a restart, and its process ended with Kit.
- **Saved chats,** with two Omniverse apps: each kept its turns, as two chats, and the second one said so once. A chat
  of 2.0 deleted in one did not come back from the other. After Kit was killed just when a turn ended, the turn was
  there. A turn added with 2.0.2 and those of 2.1.0 were both listed.
- **MCP server for the open stage,** with Claude Code 2.1.354: 50 seconds without an answer changed nothing. A second
  Omniverse said that the port is in use, and went on. With a new token, the old one was refused and the new one
  worked. In a window 300 pixels wide the section can be read, and Ctrl+C copied its line.
- **No window:** the example of [CONFIGURATION.md](CONFIGURATION.md#without-a-window), with `approve-writes` and its
  lines that save, wrote a new file with the cube, and closed Kit.
- **Record and state:** the lines of a change that a person approved, one approved for the session and one after
  turning the record to JSON; none with `off`; and `status()` with the model on and off, and with unsaved changes.
- **CLI and MCP server for a USD file,** without Kit: `/save` after `run_python` had saved, and its refusal after
  another program changed the file; `/status` with the model on and off; and a read, an edit and `undo_last` asked by
  Claude Code. No process was left.

At 43b7a49, where the suite gave the same result:

- **MCP server for the open stage,** on 107.3.7 and 110.4.2, with Claude Code 2.1.354: Approve made the change, and
  one Ctrl+Z undid it. After Deny nothing changed, and the same change was refused without a question. Approve after
  opening another stage changed nothing, and LM Chat said why. Enter in the chat approved nothing. The token showed
  and hid with its buttons.
- **Saved chats,** on 110.4.2: a chat of 2.0.2 was listed once, complete, and went on in a new file, with the old file
  unchanged. A turn was in the chat after Omniverse was closed just when it ended.
- **A move that makes a loop,** on 110.4.2: refused, with the reason, and Kit went on. Another move worked, and was
  undone.

At 767ca27, the commit before two fixes: the clock of that server, and how the scripts count the tests of Kit 110:

- **MCP server for the open stage,** on both versions: Claude Code connected, and a read asked no question. 50
  seconds without an answer, and Claude Code stopped while it waited, changed nothing. A question showed the two
  operations of a batch in full, with `##` in one of them, and "with deletions" at the top. Omniverse closed with a
  question open.
- **The chat,** on 110.4.2: send, Stop, a new chat, a saved one, an approved cube and its undo, an approval after
  opening another stage, and the window again after a restart with Autoload on.
- **No window,** in the Kit SDK 110.4.2: the example of [CONFIGURATION.md](CONFIGURATION.md#without-a-window) answered
  and closed Kit. A change was refused at once, and made with `approve-writes`. With `omni.ui` the window came back,
  and with `window=off` it did not.
- **Time to answer,** on 110.4.2: with a limit of 10 seconds, the prompt closed by itself and nothing changed.

At 2.0.2 the suite had 95 tests (saved chats 31, scene gateway 22, smoke 21, acceptance 9, Python executor 7,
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

[CI at 5036c76](https://github.com/Orlandho/LM-Chat/actions/runs/51628917117): 4,986 pytest tests
passed and 3 were skipped, with 97.2% coverage; 4,930 passed and 59 were skipped on Windows, and 4,926
and 63 on macOS; 287 vitest tests passed and 1 was skipped, with 96.7% of lines; 26 end-to-end tests
passed.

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
