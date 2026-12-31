# ADR-006: LM-Chat core v2

- Status: Accepted
- Date: 2026-12-14
- Target release: 2.0.0
- License of new code: Apache-2.0 (SPDX header in every new file)

## Context

An audit of the v1 code (1.2.x) found problems in the design, not just in single
functions:

1. **Kit everywhere.** `logic/` and `core/` import `omni` and `pxr` behind
   `try/except` fallbacks. When Kit is missing, several functions report a
   "simulated" success. Tests run only because `tests/conftest.py` replaces every
   `omni*`/`pxr*` import with a mock, so they cannot catch misuse of Kit APIs.
2. **Failures that are easy to ignore.** USD wrappers return `{"success": False}`,
   and `omni.kit.commands.execute` returns `(False, None)` instead of raising.
   Callers do not always check either.
3. **One class does everything.** The agent manager mixes provider handling, tool
   routing, code execution and retries. Tool rounds and repairs share a single
   retry counter, and a turn can end without a final answer.
4. **Provider adapters are lossy.**
   - The Anthropic path drops tool messages and always sends `temperature`.
   - Provider normalization is duplicated in the extension and the router.
5. **The code "sandbox" is not one.** The AST allowlist includes `omni` and `pxr`.
   That lets it delete files, export layers, enable extensions and run any Kit
   command. The undo group is also kept open across an `await`.
6. **MCP is unused.** The MCP registry is never instantiated. Its output would have
   reached the model unmarked.
7. **Packaging.**
   - The package `__init__` star-imports the legacy module.
   - The `MyExtension` alias makes Kit start the extension twice: Kit starts every
     `IExt` subclass it finds in the module namespace and does not deduplicate them
     (Kit SDK `kernel/py/omni/ext/_impl/_internal.py`).

## Decision

### Structure

The extension stays a single Kit extension with one Python package,
`orlandodorival.lm_chat`. Its v2 code is split into ten layers (`app` was added in
#163, `cli` in LMCHAT-37, `mcp_server` in LMCHAT-40, `live_server` in LMCHAT-81). Each layer may only import the layers listed for it:

| Layer | Purpose | May import |
|---|---|---|
| `domain` | Immutable values, the stream events (`StreamEvent` union) and the error types. Standard library only. | (nothing) |
| `providers` | The `ChatProvider` port, plus two HTTP adapters on aiohttp. | `domain` |
| `scene` | The `SceneGateway` port, plus pxr read and conversion helpers. | `domain` |
| `tools` | The `Tool` port, typed scene tools, `run_python` and the MCP client. | `domain`, `scene` |
| `agent` | The `AgentLoop` port and its implementation, the `ToolExecutor`, the `ApprovalGate` port, UI events. | `domain`, `providers`, `scene`, `tools` |
| `app` | Settings and history stores, the logic of the chat window (`ChatController`: sending, Stop, saving and changing chats; here since LMCHAT-88), the Kit-free composition of the agent graph (`build_services`), and the switch, token and state of the server for the open stage (`LiveController`). Never imports `omni`, `carb` or `pxr`. Added in #163. | `domain`, `providers`, `scene`, `tools`, `agent`, `live_server` |
| `cli` | A second host of `build_services`: the agent on a USD file with usd-core, a terminal approval gate, and a headless session API for scripts. Never imports `omni` or `carb`; reaches `pxr` only through `scene`. `kit` does not import it. Added in LMCHAT-37. | `domain`, `providers`, `scene`, `tools`, `agent`, `app` |
| `mcp_server` | Serves the scene tools on a USD file to MCP clients, over stdio. No model and no agent loop. The only layer that uses the MCP Python SDK, an optional extra; Kit does not load it, so the SDK's conflict with Kit's packages does not apply. Added in LMCHAT-40. | `domain`, `scene`, `tools`, `agent` (the tool executor and the untrusted-data envelope), and one module of `app`, `settings_file`, only from its `main` ([why](#the-settings-of-the-mcp-server-for-a-file)) |
| `live_server` | Serves the scene tools on the stage that is open in Omniverse to MCP clients of the same computer, over HTTP. Runs inside Kit, so it is written on aiohttp, without the SDK, but it does not know Kit. Its own host asks the user about each change, with a gate that has nothing to do with that of the chat. Added in LMCHAT-81. | `domain`, `scene` (the port), `tools`, `agent` (the tool executor, the approval port and the untrusted-data envelope) |
| `kit` | The single `IExt` and Kit-side wiring, the omni.ui window, Kit adapters. Until #163 it also held the settings and history stores, and until LMCHAT-88 the logic of the window. What the window draws, its texts and its colors are in modules without Kit (`_plan`, `_transcript`, `_display`, `_theme`; LMCHAT-82; `_settings_plan`; LMCHAT-129). | everything except `cli` and `mcp_server` |

Three hard rules apply on top of the layering:

- Only `kit/` imports `omni` or `carb`.
- Only `mcp_server/` imports `mcp` (the SDK).
- Only `scene/` imports `pxr`. `kit/` gets pxr objects from `omni.usd` and calls
  `scene` helpers when it needs pxr values.

These rules, and the layer table, are enforced by `tests/v2/test_import_boundaries.py`
(static, on the source) and `tests/v2/test_import_isolation.py` (a clean interpreter
without Kit).

### Contracts

The contracts are in code. They are Protocols, and each skeleton implementation
explicitly subclasses its Protocol, so pyright checks that it conforms. The full
contract text is in each docstring.

- **`domain`**
  - `Message`, `ToolCall`, `ToolResult` and `ReasoningBlock` are frozen dataclasses.
  - Fields that hold JSON (tool arguments, tool schemas) store JSON text, so every
    domain value is deeply immutable and hashable.
  - `ToolCall.arguments_json` is kept exactly as the model sent it, even when it is
    not valid JSON. The agent needs it as-is to ask for a repair.
  - `Message.unsent` marks the messages of a turn that the model refused, or that a content
    filter of the provider left without any text. They stay in the chat for the reader, and
    no request carries them (LMCHAT-84).
- **`StreamEvent`** is the union `TextDelta | ReasoningDelta | ToolCallDelta | Done | StreamError`.
  - A stream ends with exactly one terminal event, `Done` or `StreamError`.
  - `Done.message` is the complete assistant message, including tool calls and
    reasoning signatures. It is the only thing the agent uses to update the
    conversation. Deltas are for display only.
- **`ChatProvider`**
  - `stream(ChatRequest) -> AsyncIterator[StreamEvent]` never raises for HTTP,
    network, timeout or protocol failures; those become a `StreamError`. Only
    cancellation propagates. Closing the iterator releases the connection.
  - `list_models()` returns the model catalog.
  - `context_window(model)` asks the server how many tokens a request and its answer can have
    together, or returns None; it never raises. `assumed_window()` is what to count on then.
  - `aclose()` releases the session.
- **`SceneGateway`**
  - Reads: `snapshot(limits)`, `describe_prim(path)`, `find_prims(query)`, and (added
    by LMCHAT-17) `audit_missing_assets(limits)` and `layer_stack()`.
  - `values_before(ops)` (added by LMCHAT-132) is what each op would take the place of, for the user who
    approves the batch: only what is certain. No tool returns it. Empty when the gateway cannot tell.
  - Writes: `apply(ops: Sequence[SceneOp]) -> ApplyResult`, all or nothing.
  - `stage_key()` (added by LMCHAT-83) is the identity of the open stage: another value after
    another stage was opened, also when it is the same file. None when the host never changes stage.
  - Every method is synchronous and runs on the main thread.
  - In Kit, a batch is one undo step. Each command runs inside the undo group with no
    `await` in between, and a `(False, _)` result counts as a failure.
  - On failure, the ops already applied are reverted and `SceneApplyError` is raised.
- **`Tool`**: `spec` (a `ToolSpec` with an `effect`, and `on_stage` for an `EXTERNAL` tool that
  also acts on the stage), `preview(arguments)`, `must_ask(arguments)` (why the user must be
  asked even after approving changes in advance; "" by default), `changes(arguments)` (a line for each change
  with the value of now, for the user only; none by default) and `async run(arguments) -> str`.
- **`ApprovalGate`**: `async request(ApprovalRequest) -> ApprovalDecision`. `ApprovalRequest.changes` reads
  the stage, so a gate calls it once, when it shows the request (LMCHAT-132). `SessionApproval`
  holds the opt-in to approve `WRITE` calls for the session, without Kit. `WindowApproval`
  (`app/window_approval.py`, LMCHAT-132) is the gate of the window: it says what to ask, which clicks count and
  when the question goes away, and `kit/approval.py` draws it. `RuleApproval` is the gate of
  a host with nobody to ask (LMCHAT-103): `build_services(approval=None)` makes one with the rule of the
  settings. A gate says who or what decided with `ApprovalRequest.tell(DecidedBy)`, for the record
  (LMCHAT-106). The decision does not depend on it, and a gate that says nothing works as before.
- **`ToolExecutor`** (added by LMCHAT-89; `agent/tool_executor.py`) is the only code that calls a
  `Tool`, for every host in which a model calls tools: the agent loop and the MCP server.
  - `ToolExecutor(tools, approval, stage_key, timeout_s, approval_timeout_s)` keeps the tools. A host
    sees their `specs` and `effects`, never a `Tool`. A test checks this on the source.
  - `prepare(call, scope)` finds the tool, parses the arguments, compares the stage, makes the
    preview and asks the `ApprovalGate`, which has `approval_timeout_s` to answer (None: no limit).
    It returns a `ReadyCall`, or the `ToolOutcome` of a call that will not run.
  - `ReadyCall.run()` compares the stage again and runs the tool, with the time limit. It works
    once. A `ReadyCall` is a ticket: the executor keeps what it stands for, so one that `prepare` did
    not give out runs nothing.
  - `CallScope` is what one turn, or one client of a server, remembers: its stage and the calls
    that the user denied.
  - `ToolOutcome` has a kind, the text and the exception. `tool_result` words it for the model of the
    chat; the MCP server has its own words.
  - An optional `on_call` hears of each call once, when it has ended, also when it was cancelled
    (LMCHAT-106): the outcome, who or what decided, and how long the tool ran. It changes nothing, and
    if it fails the call goes on.
  - Undo is not in it. The MCP server takes its checkpoints around `ReadyCall.run()`.
- **`AgentLoop`**: `run_turn(history, user_message) -> AsyncIterator[AgentEvent]`.
  - `AgentBudgets` has separate limits: `max_tool_rounds`, `max_repairs` and
    `max_calls_per_round`. `approval_timeout_s` limits each wait for an approval; by default there
    is no limit.
  - When a budget is exhausted, the loop makes one final request with no tools, so
    the user always gets an answer.
  - `TurnFinished.new_messages` is the only way to update the history.
  - A call that acts on the stage runs only on the stage that was open when the turn started, or
    on one that approved `run_python` code of the same turn opened.
  - `TurnFinished.cut_by` says why the last answer is incomplete: the output token limit, a
    content filter of the provider or the model's context window. No tool call of an answer
    that one of them cut runs (LMCHAT-84).
  - The loop decides what a request carries of the history. A refused turn is left out; if a
    tool that can change something had run in it, a note of the app names the tool. A request
    that does not fit the model's context window is sent again with the earlier turns as an
    outline, then with long results of the current turn cut too, then without the results of that
    turn that the model has already seen, and `HistoryShortened` tells
    the host each time. The history itself stays complete (`agent/_conversation.py`).
    After an answer that filled the window, which gives no error, the next requests of that
    conversation go in the shorter form from the start (LMCHAT-110; `agent/_window.py`).
    So that both stay rare, the loop estimates each request before it sends it. Over a limit it
    leaves out the text of old tool results, and then the oldest turns go as an outline
    (LMCHAT-90; `agent/_budget.py`).

### Error model

An operation that fails raises a subclass of `LMChatError`. No layer reports failure
through status dicts or booleans. The one exception is the provider stream: it
reports failure in-band, as `StreamError`, so that the consumer always sees a
terminal event.

### Concurrency model

- One asyncio loop, Kit's own, on the main thread. Since LMCHAT-108 a thread writes the chat to the disk
  after each turn (`app/sessions.py`).
- `ChatController` starts a turn with `asyncio.ensure_future` and keeps the task so it can
  cancel it. omni.ui callbacks have no running loop.
- Scene calls are synchronous inside the coroutine, so they run on the main thread.
  No `await` happens inside an undo group.
- Cancelling a turn propagates `CancelledError`, and any scene changes already applied stay
  applied and can be undone. If a `WRITE` or `EXTERNAL` call had started, a last
  `TurnFinished` with the reason `STOPPED` comes before the error, with a result for every
  call, and the host adds its messages to the history. Otherwise the history does not change.
  Until LMCHAT-84 it never changed, so the model did not know of a change that stayed.

### Connecting

Since LMCHAT-105 the host recovers by itself. `app/connection.py` holds this logic, outside Kit, so that
pytest covers it.

- Building the graph is tried again only when waiting can help: `ProviderError.retryable`, or a server that
  lists no model. A turn is never repeated.
- The provider and the model come before the MCP servers in `build_services`, so a try that fails costs one
  request. The settings are read once for each connection, not at each try: a file that is being edited would
  end the tries, and its warnings would be logged each time. Since LMCHAT-126 a message of the user also looks whether
  they changed (see "Settings that change", below).
- `ChatController.submit` takes a message while there is no connection, if it is tried again and again. It
  asks for a try at once. A message that cannot be sent goes back to the view, so its text is never lost.
- One graph at a time: the next one is built only when every older one has closed.
- An `AgentLoop` keeps its tools for its whole life, as before. When an MCP server brings new ones,
  `build_services` has the next turn use a new loop. The alternative was a loop whose tools change, which
  puts at risk what a turn in progress may call.

### Without a window

Since LMCHAT-104 the extension also runs in a Kit app without an interface.

- `omni.ui`, `omni.kit.uiapp` and `omni.kit.mainwindow` are optional dependencies, and since LMCHAT-137
  `omni.kit.menu.utils` and `omni.kit.actions.core`, for the entry in the menu Window. Kit does not enable an
  optional dependency, but
  [starts it first if the app has it](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/extensions_advanced.html),
  so in an app with an interface nothing changes. NVIDIA
  [allows this](https://github.com/NVIDIA-Omniverse/kit-app-template/blob/main/templates/apps/kit_service/README.md#customization)
  for an extension that a headless service also uses, if its imports are guarded too.
- Only `kit/window.py`, `kit/settings.py`, `kit/approval.py`, `kit/problems.py`, `kit/menu.py` and `kit/live.py` import
  `omni.ui`, and `kit/extension.py` imports them only when it creates the window. A test checks it on the source.
- The setting `/exts/orlandodorival.lm_chat/window` is `auto`, `on` or `off`. `auto` looks for what the
  window needs, never for a Kit version or for `--no-window`, which keeps the interface.
- Without a window the approval gate is None: `build_services` puts in its place the rule that the user chose
  in the settings, which refuses every change by default. `LogView` is the `ChatView`.

### The settings of the MCP server for a file

Amended on 2026-12-24 (LMCHAT-125). From 2.2 on, one settings file holds for every program, so the MCP server for a
file takes from it whether clients may change the stage, and whether it saves at the end. An option wins.

- `mcp_server` still may not import `app`, with one exception: `mcp_server/main.py` imports `app/settings_file.py`.
  That module knows where the file is and what counts as a permission in it, and reads the group `file_server`.
  `app/settings.py` takes the same rules from it, so the two cannot come to differ.
- `SettingsStore` was not an option. It would bring profiles, keys and the code that changes the file into a
  process that answers to other AIs. Now that process has none of them, and a test checks it on the source.
- `mcp_server/server.py`, which answers the clients, imports nothing of `app`. It gets the permission as an argument,
  as before, so no message reaches the settings.
- What is not right gives no permission, and is never an error: the client would only see that the server does not
  start. The server is read-only then, and stderr has one warning.

### Settings that change

Added on 2026-12-25 (LMCHAT-126). Every program reads one settings file, so one that is open has to notice when another
changes it.

- **It looks before a message or a call, and only then.** Watching the file would need a thread or a timer in each program,
  and would change settings in the middle of a turn. The look compares a digest of the two small files, because on some
  systems two writes can have the same time and size.
- **What allows less counts at once, what allows more waits** for a new start or for a click in the same window. A program
  cannot know who wrote the file, and an approved call of the model can write files. So the file is enough to lose a
  permission and not enough to gain one.
- `app/settings_in_use.py` holds the rule as a comparison of two `AppSettings`, without files or Kit, and a table with every
  field. The hosts only do what it says: show the notices, change the limits or connect again. The MCP server for a file has
  its own small form in `app/settings_file.py`, because it may not import the rest of `app`.
- A changed MCP server is a server that goes and one that comes. To go on with the old command until the next start was the
  alternative: then a server that the user corrected, because it was wrong, would go on running.

### Security model

1. **Typed tools are the main path.** Scene changes go through `SceneOp` batches.
   Each op is validated when it is constructed, and the batch is applied all or
   nothing as one undo step.
2. **Every tool declares an effect**, and `ToolExecutor` enforces it, in the agent loop and in the
   MCP server alike. The approval gate only asks the user. That of the MCP server cannot ask, so it
   approves `WRITE` calls with `--allow-writes` or, since LMCHAT-125, with that permission in the settings
   file, and nothing else.
   - `READ`: never asks for approval.
   - `WRITE`: asks for approval. The gate may remember a per-session opt-in. Since LMCHAT-83
     the opt-in is for one stage and one chat, the window shows it and withdraws it with one
     click, and a change whose attribute name or value shows that it can run code or reach another
     machine asks in spite of it. That is a check of text, with known misses (see "What is not
     protected" in `docs/SECURITY_MODEL.md`). The command line, with one stage and maybe nobody to
     ask, keeps its opt-in for every `WRITE`.
   - `EXTERNAL`: asks for approval on every call. It is never remembered.
   - With nobody to ask, a change is refused (LMCHAT-103, a decision of the owner, 2026-12-22). The
     owner of a server can choose, before the start, a rule that approves the `WRITE` calls that the
     opt-in covers. No rule approves the others: with nobody to look at it, code would run on the word of
     the model.
   - An approval is for the stage that was open when the turn started. On another one, a call that
     acts on the stage is refused, before asking and again right before it runs. The exception is a
     stage that an approved `EXTERNAL` call that acts on the stage (`run_python`) opened itself: the
     turn goes on in it, and the opt-in does not. The executor accepts it only if the call never
     suspended, because then the user could not have opened it.
3. **`run_python` runs trusted code. It is not a sandbox.**
   - The code runs in the Kit process with every right that process has: files,
     network, subprocesses, Kit settings and extensions.
   - Its effect is `EXTERNAL`, so every call is confirmed. The user sees the full
     code plus lint warnings before approving. Since 2.0.1 the prompt in Kit also says
     what Ctrl+Z does not undo.
   - Since 2.2 it is on by default, in Kit and in the CLI, so that the model can animate a
     scene and program it (LMCHAT-138). It is offered only where somebody can answer the
     question, and `allow_python` in the settings file turns it off. It was always on in Kit
     in 2.0.0. From 2.0.1 to 2.1 it was off there unless `allow_python_in_kit` was on, and
     before 2.2 the CLI had it only with `--enable-run-python`. While it is not offered, the
     system prompt does not name it.
   - The lint is a usability aid, not a security control. There is no import
     allowlist.
   - Real isolation would need a separate process that we can kill and that has no
     access to the live stage. That is out of scope for 2.0 (see the rejected
     alternatives).
4. **MCP output is untrusted.**
   - MCP servers are subprocesses that the user configures. Every MCP tool is
     `EXTERNAL`.
   - Tool descriptions and outputs are untrusted data. Their `ToolResult.trusted` is
     False, and the agent puts that content in an untrusted-data envelope before the
     model sees it. The UI marks it too.
   - This follows the MCP specification: tool descriptions "should be considered
     untrusted" unless they come from a trusted server.
5. **Secrets.**
   - `ProviderConfig.api_key`, `ProviderConfig.extra_headers` and
     `McpServerConfig.env` are excluded from `repr`.
   - Error messages and events never contain secrets.
   - Request headers are never logged.
6. **Prompt injection.** Scene text (prim names, attribute strings) and tool output
   can carry instructions aimed at the model. The control against that is approval
   of `WRITE` and `EXTERNAL` calls, not prompt wording.

### Providers

There are three wire adapters:

- **OpenAI-compatible Chat Completions.** This covers LM Studio, Ollama, OpenAI, and
  Gemini through its OpenAI-compatible endpoint (preset `gemini_openai`).
- **Anthropic Messages.**
- **Gemini API** (`models/{model}:streamGenerateContent?alt=sse`, preset `gemini`). It
  converts tool schemas to the OpenAPI subset Gemini accepts (falling back to
  `parametersJsonSchema` when a schema cannot be expressed), and keeps each thought
  signature in the part it came with. The key goes only in the `x-goog-api-key` header.
  No Google SDK.

The model catalog comes from `GET /models`. The adapters use aiohttp, which Kit
already bundles (`exts/omni.kit.pip_archive/pip_prebundle/aiohttp`, 3.12.14 in Kit
107.3.7).

MCP runs on our side for every provider, as `EXTERNAL` tools.

### Logging and tooling

- **Logging.** Library code uses stdlib `logging` only, with no file handlers. `kit/`
  decides where logs go. (v1's logger writes to the user's home directory, including
  during tests.)
- **What the agent did** (LMCHAT-106; `app/activity.py`): one line for each turn and each tool call, in the logger
  `orlandodorival.lm_chat.activity`, as text or as JSON. `ActivityRecord` is around the loop and its provider, and
  observes the executor, so neither the loop nor its events know of it. It writes no file: systemd, Docker and Kit
  already keep the output. It has kinds, names and numbers, and texts only if the owner asks for them.
- **The state** (`app/status.py`) is found when somebody asks for it, with the list of models of the server. A server on
  the internet is never asked in the background, which would cost requests. Since 2.2, one on this computer or in its
  network is, every 30 s, while the user can see the window (LMCHAT-167): it can go off, or lose its model, and "Ready"
  would then be false. A list of models loads no model.
- **Linting and type checking.**
  - `ruff.toml` and `pyrightconfig.json` cover only the v2 package and `tests/v2`.
  - pyright runs in strict mode. Its rules are relaxed only for missing stubs: `omni`
    in `kit/`, and `pxr` in `scene/` because usd-core ships no type stubs.

## Rejected alternatives

1. **Refactor v1 in place.** The coupling to Kit runs through every module, and the
   contracts would keep v1's shapes (dict results, fallbacks).
2. **Several Kit extensions (core, UI, MCP).** This adds versioning and dependency
   overhead for one product. Layers inside one package give the same isolation, and
   tests enforce it.
3. **Official provider SDKs, or an agent framework.** Either would add dependencies
   to Kit's Python and risk version conflicts with Kit's bundled packages. We need
   only two wire formats, and the transport is already in Kit.
4. **LM Studio's native API for MCP.** Its native `/api/v1/chat` endpoint supports
   MCP, but its OpenAI-compatible endpoints do not. Using it would tie MCP to one
   vendor.
5. **Keep the AST allowlist as a security boundary.** With `omni` and `pxr` allowed it
   is not a boundary, and calling it one misleads users.
6. **Run `run_python` in a separate process now.** The code needs the live stage,
   which a separate process cannot reach without a remote stage API. Deferred.
7. **Pydantic models for the domain.** That would add a dependency to Kit, and frozen
   dataclasses with small validators are enough.

## Consequences

### Positive

- Each layer can be tested without Kit:
  - providers against local HTTP test servers;
  - scene logic against usd-core;
  - the agent with scripted fake providers;
  - the logic of the chat window with a view that records what it is told.
- Parallel work by file ownership (see `v2-work-breakdown.md`).
- Failures cannot be silently ignored.
- The UI always gets a terminal event and a final answer, unless the turn is cancelled.

### Negative

- Until cutover, v1 and v2 code coexist. `config/extension.toml` still loads v1, and
  the package `__init__` still star-imports the legacy `extension` module. Importing
  any v2 module therefore runs that guarded import first.
- pyright cannot check pxr attribute access without stubs.
- `run_python` stays as powerful as Kit itself, so users must read what they approve.

### Cutover steps

The cutover is done by the Kit/UI work and the migration work together:

1. In `config/extension.toml`, list two python modules:
   - `orlandodorival.lm_chat.kit.extension`: the single `IExt`;
   - `orlandodorival.lm_chat.kit`: so that omni.kit.test discovers
     `orlandodorival.lm_chat.kit.tests`. omni.kit.test looks for a `.tests` submodule
     of each listed python module (Kit SDK
     `exts/omni.kit.test/omni/kit/test/ext_utils.py`).
2. Reduce the package `__init__` to metadata, with no imports.
3. Set the version to 2.0.0.
4. Delete the v1 modules and the meta-path mocks.

## References

- Kit SDK 107.3.7, local copy (source of truth for Kit APIs):
  - `exts/omni.kit.commands/omni/kit/undo/undo.py`: `begin_group`, `end_group`,
    `group`.
  - `exts/omni.usd/omni/usd/commands/usd_commands.py`: command signatures.
  - `extscore/omni.kit.async_engine`: loop running only during `run_once`.
  - `exts/omni.ui/omni/ui/_ui.pyi`: omni.ui API.
- LM Studio REST API (native `/api/v1/chat` and MCP; OpenAI-compatible endpoints):
  https://lmstudio.ai/docs/developer/rest
- Gemini OpenAI compatibility (base URL
  `https://generativelanguage.googleapis.com/v1beta/openai/`, streaming, tools):
  https://aistudio.google.com/docs/openai
- Gemini API, native adapter:
  - `streamGenerateContent` request and response (contents, systemInstruction, tools,
    toolConfig, finishReason, promptFeedback, usageMetadata):
    https://aistudio.google.com/api-reference/generate-content/stream-generate-content
  - model list: https://aistudio.google.com/api-reference/models/list-models
  - thought signatures in function calling:
    https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures
- Anthropic streaming events:
  - event types: `message_start`, `content_block_*`, `message_delta`, `message_stop`,
    `ping`, `error`;
  - delta types: `text_delta`, `input_json_delta`, `thinking_delta`,
    `signature_delta`.

  https://platform.claude.com/docs/en/build-with-claude/streaming
- MCP specification 2026-07-28:
  - Transports: stdio uses newline-delimited JSON-RPC, and clients fall back for
    servers on earlier revisions, which use an `initialize` handshake.
    https://modelcontextprotocol.io/specification/2026-07-28/basic/transports
  - Security principles: hosts must get consent before invoking tools, and tool
    descriptions are untrusted.
    https://modelcontextprotocol.io/specification/latest
