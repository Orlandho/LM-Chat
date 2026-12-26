# LM-Chat v2: architecture overview

This page shows the v2 layers, how data flows through them, and what happens in one
turn. The decision behind it is [ADR-006](ADR-006-core-v2.md). Paths are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/` unless they start with `tests/`.

## Layers

One Kit extension, one Python package, ten layers. A layer may import only the layers
listed for it.

| Layer | Holds | May import |
|---|---|---|
| `domain/` | Frozen values (`Message`, `ToolCall`, `ToolResult`, `SceneOp`s), the `StreamEvent` union, the `LMChatError` hierarchy. Standard library only. | nothing |
| `providers/` | `ChatProvider` port; `OpenAICompatProvider`, `AnthropicProvider`, `GeminiProvider` (aiohttp); `LmStudio`, for its own API: what is in its memory. | `domain` |
| `scene/` | `SceneGateway` port; pxr read helpers; `UsdSceneGateway` (usd-core, for tests and the CLI); `UsdFileStage` (a stage opened from a file, with checkpoints and saving); `LayerHistory` (what undo keeps of each layer). | `domain` |
| `tools/` | `Tool` port; scene tools, the tools about Omniverse itself (`app_tools.py`), `run_python`, the MCP client (`McpHub`). | `domain`, `scene` |
| `agent/` | `AgentLoop` and `ApprovalGate` ports; `ToolCallingAgentLoop`; `ToolExecutor`, the only code that runs a tool; UI events. | `domain`, `providers`, `scene`, `tools` |
| `app/` | `SettingsStore` and `AppSettings`, `SettingsInUse` (what a program that is open does when they change), `HistoryStore` and `SessionManager` (saved chats: save, restore, list, open, delete, quarantine), `chat_files` (export a chat to a file of the user and import one, for the window and the command line), owner-only JSON files that are written atomically or only added to, `ChatController` (the logic of the chat window: send, Stop, save and change chats) with its `ChatView` port, `Connection` (connects it, and follows the settings), `WindowApproval` (the question about a change: what it says, and which clicks count) with its `QuestionView` port, `LogView` (the view of an app without a window: the log), `ActivityRecord` (a line of the log for each turn and each tool call), `StatusProbe` (the state of the agent, when asked), `build_services`, the Kit-free composition of the agent graph, `LiveController` (the switch, the token and the state of the MCP server for the open stage) with its `LiveView` port, and `SettingsController` (the settings panel without its drawing: `PanelState` out, clicks in) with its `SettingsView` port. | `domain`, `providers`, `scene`, `tools`, `agent`, `live_server` |
| `cli/` | The command-line host: the headless `StageSession` API (`open_stage`, `open_session`), the terminal approval gate, the REPL and `--json` output, and `run_python` in the CLI process (on by default on a terminal). | `domain`, `providers`, `scene`, `tools`, `agent`, `app` |
| `mcp_server/` | The MCP server on a USD file: the scene tools with annotations and structured results, `undo_last`, `save_stage`, and the stdio command. | `domain`, `scene`, `tools`, `agent`, and of `app` only `settings_file.py` |
| `live_server/` | An MCP server over HTTP for the stage that is open in Omniverse: the protocol, the token and the limits; the `LiveStage` port for its host; `SceneHost`, the scene tools with a `ToolExecutor` of their own; and `Questions`, the gate that asks the user about each change. | `domain`, `scene`, `tools`, `agent` |
| `kit/` | The single `IExt`, the omni.ui window, `ApprovalCard` (the question about a change), `KitSceneGateway`, `KitPythonExecutor`, `atomic_undo_group`, `LivePanel` (the questions of the server for the open stage), `SettingsPage` (the settings, in the same window as the chat), and the Kit side of start-up and shutdown. | everything except `cli` and `mcp_server` |

Three more rules: only `kit/` imports `omni` or `carb`, only `scene/` imports `pxr`, and
only `mcp_server/` imports `mcp`, the MCP Python SDK (an optional extra; `tools/mcp.py` is
our own client). The Kit window and the CLI are two hosts of the same `build_services`
graph. The MCP server is a third host of the scene tools only: the MCP client brings the
model and asks for approval. It runs them through the same `ToolExecutor` as the agent loop,
with one permission for all changes, from `--allow-writes` or the settings file. The server for the open stage is a fourth host, inside Kit: the other
AI brings the model, and LM Chat asks the user about each change.
`tests/v2/test_import_boundaries.py` checks the table and these rules on the source of
every module. `tests/v2/test_import_isolation.py` imports the non-Kit layers in a clean
interpreter without Kit.

## Data flow

```mermaid
flowchart TD
    User(["User"])

    subgraph KIT["kit/ (only layer that imports omni and carb)"]
        Window["ChatWindow<br/>kit/window.py, _plan.py"]
        KitScene["KitSceneGateway<br/>kit/scene_gateway.py"]
        Executor["KitPythonExecutor<br/>kit/python_executor.py"]
        UndoGroup["atomic_undo_group<br/>kit/undo.py"]
    end

    subgraph APP["app/"]
        Chat["ChatController<br/>app/chat.py"]
        Gate["WindowApproval<br/>app/window_approval.py"]
        Connect["Connection<br/>app/connection.py"]
        Compose["build_services<br/>app/compose.py"]
        Settings[("settings.json<br/>app/settings.py")]
    end

    subgraph AGENT["agent/"]
        Agent["ToolCallingAgentLoop"]
        Calls["ToolExecutor<br/>agent/tool_executor.py"]
    end

    subgraph PROVIDERS["providers/"]
        Adapter["OpenAICompatProvider, AnthropicProvider<br/>or GeminiProvider"]
    end

    subgraph TOOLS["tools/"]
        ReadTools["READ: scene_snapshot, describe_prim, find_prims,<br/>audit_missing_assets, get_layer_stack"]
        ApplyOps["WRITE: apply_scene_ops"]
        RunPython["EXTERNAL: run_python<br/>(asks before each run)"]
        AppReads["READ, in Kit: find_omniverse_functions,<br/>set_view"]
        AppCalls["EXTERNAL, in Kit: run_omniverse_function,<br/>scene_file"]
        McpTools["EXTERNAL: mcp__server__tool"]
    end

    LLM[("Model endpoint<br/>LM Studio, Ollama, OpenAI, Gemini, Anthropic")]
    McpServers[["MCP server subprocesses (stdio)"]]
    Stage[("Open USD stage")]

    Settings -->|"profiles, MCP servers, budgets"| Compose
    Connect -->|"tries until it can"| Compose
    Connect -.->|"attaches the agent"| Chat
    Compose -.->|"builds at startup"| Agent
    User -->|"prompt, Send or Stop"| Window
    Window -->|"submit, stop"| Chat
    Chat -->|"run_turn(history, user message)"| Agent
    Agent -->|"ChatRequest with tool specs"| Adapter
    Adapter -->|"HTTP request, streamed response"| LLM
    Adapter -->|"deltas, then Done or StreamError"| Agent
    Agent -->|"AgentEvents"| Chat
    Chat -->|"ChatView calls"| Window
    Agent -->|"tool call"| Calls
    Calls -->|"outcome"| Agent
    Calls -->|"WRITE or EXTERNAL call"| Gate
    Gate -->|"what to ask, in a card"| Window
    Window -->|"where the card is, and the clicks"| Gate
    Gate -->|"APPROVED or DENIED"| Calls
    Calls -->|"READ call, or approved call"| ReadTools
    Calls --> ApplyOps
    Calls --> RunPython
    Calls --> McpTools
    Calls --> AppReads
    Calls --> AppCalls
    ReadTools --> KitScene
    ApplyOps -->|"SceneOp batch"| KitScene
    KitScene --> UndoGroup
    RunPython --> Executor
    Executor --> UndoGroup
    UndoGroup -->|"Kit commands, one undo step"| Stage
    AppReads -->|"lists, selection, viewport"| App["Omniverse: actions, commands,<br/>settings, extensions, files"]
    AppCalls -->|"official functions"| App
    KitScene -->|"reads"| Stage
    McpTools -->|"JSON-RPC over stdio"| McpServers
```

What the diagram does not show:

- `domain/` is used by every layer.
- At the start of each turn the loop puts a bounded scene snapshot in the system
  message (`SceneGateway.snapshot`, default limits in `domain/scene.py`: 200 prims,
  depth 6).
- READ calls skip the gate. WRITE and EXTERNAL calls run only after `APPROVED`.
- The MCP server for the open stage is a second way to the same `KitSceneGateway`, next to the chat and with nothing in
  common with it but the scene tools: another AI, HTTP on 127.0.0.1, `LiveServer`, `SceneHost`, a `ToolExecutor` of its own,
  and `Questions` in place of `WindowApproval`. The two meet in one place: while a turn of the chat runs, changes of
  other AIs are refused (`live_server/host.py`).
- With no window there is nobody to ask, and `RuleApproval` (`agent/approval.py`) takes the place of
  `WindowApproval`: it answers at once, and refuses every change unless the settings say otherwise.

## One turn

```mermaid
sequenceDiagram
    actor User
    participant Window as ChatWindow / ChatController
    participant Agent as ToolCallingAgentLoop with its ToolExecutor
    participant Provider as ChatProvider
    participant Gate as WindowApproval
    participant Tool as apply_scene_ops
    participant Scene as KitSceneGateway
    participant Undo as omni.kit.undo

    User->>Window: type a prompt, press Send
    Window->>Agent: run_turn(history, user message) in an asyncio task
    Agent->>Scene: stage_key(), then snapshot(limits) for the system message
    Agent->>Provider: stream(ChatRequest with tools)
    Provider-->>Agent: TextDelta and ReasoningDelta events
    Agent-->>Window: deltas, rendered as they arrive
    Provider-->>Agent: Done, assistant message with tool calls
    Agent->>Tool: preview(arguments)
    Agent->>Gate: request(ApprovalRequest)
    Gate->>User: card in the chat with what the call does
    alt user approves
        User-->>Gate: Approve
        Gate-->>Agent: APPROVED
        Agent->>Scene: stage_key(), to refuse the call if another stage is open now
        Agent->>Tool: run(arguments)
        Tool->>Scene: apply(ops)
        Scene->>Undo: begin_group, Kit commands for each op, end_group
        alt every op succeeds
            Scene-->>Tool: ApplyResult
        else an op fails
            Scene->>Undo: undo the group
            Scene-->>Tool: SceneApplyError, rolled back
        end
        Tool-->>Agent: result text, or ToolExecutionError
    else user denies or closes the window
        User-->>Gate: Deny
        Gate-->>Agent: DENIED, the call does not run
    end
    Agent-->>Window: ToolCallFinished(result)
    Agent->>Provider: next round, with the tool results
    Provider-->>Agent: Done, final answer
    Agent-->>Window: TurnFinished(COMPLETED, new messages)
    Window->>Window: append the new messages to the history and save the chat
```

The same turn with a READ tool skips `preview` and the gate. With `run_python`, the tool
calls `KitPythonExecutor`, which runs the code inside `atomic_undo_group`.

## Rules the loop follows

From the `AgentLoop` contract (`agent/loop.py`) and `ToolCallingAgentLoop`
(`agent/tool_calling_loop.py`):

- Tool calls of one round run one after another, in the order the model sent them.
- `ToolExecutor` (`agent/tool_executor.py`) checks each call, asks the gate about it and runs it. The
  loop holds no tool, so it cannot run one in another way. Undo stays with the host.
- The gate has `approval_timeout_s` to answer, if the budgets set one. Then the question goes away and the call
  is refused as one that nobody answered, not as one that the user denied.
- Budgets (`AgentBudgets`) are counted separately: tool rounds, repairs (rounds with
  at least one invalid call) and calls per round. When `max_tool_rounds` or
  `max_repairs` runs out, the loop makes one final request, whose tools cannot be called, and
  ends with `TOOL_BUDGET_EXHAUSTED` or `REPAIR_BUDGET_EXHAUSTED`. That request tells the model
  that no more tools can be used; the notice is not stored.
- `TurnFinished.no_answer` marks a turn whose last message is only tool calls written as
  text, or is empty after a budget ran out. The message itself is kept.
- `TurnFinished.cut_by` says what ended an incomplete last answer: the output token limit, a
  content filter or the context window. No tool call of an answer that one of them cut runs.
- A `StreamError` ends the turn with `PROVIDER_ERROR` and the messages so far. If the model
  refused the turn, or a content filter stopped its last answer before any text, the messages
  are marked `unsent`, and no later request carries them.
- Before each request the loop estimates its tokens (`agent/_budget.py`). Over the limit, which is the
  context window without room for the answer and never more than 60,000 tokens, the text of old tool
  results is left out, and then the oldest turns become an outline. The calls stay with their results, and
  what the model read in this turn stays whole. `HistoryShortened` tells the host.
- A request that does not fit the model's context window all the same is sent again in a shorter form,
  at most three times (`agent/_conversation.py`). The history stays complete.
- An answer that ends by length ends by the context window if the tokens of the request and the
  answer reach the window that `ChatProvider.context_window` tells. The next requests of that
  conversation are shorter from the start (`agent/_window.py`).
- The last event is always `TurnFinished`, unless the turn is cancelled. Then
  `CancelledError` propagates. Scene changes already applied stay applied and can be undone.
  If a WRITE or EXTERNAL call had started, `TurnFinished` with `STOPPED` comes first, so that
  the history tells the model about the change; otherwise the history does not change.
- `TurnFinished.new_messages` is the only way the history grows.

## Threading

- The code of LM Chat runs on Kit's main thread and asyncio loop, except one thing: after a turn, a thread
  writes the chat to the disk (`SessionManager.record_after_turn_async`). The user can send again
  meanwhile. Opening, starting, deleting or refreshing chats waits for that write, and so does closing.
- omni.ui callbacks have no running loop, so `ChatController.submit` starts the turn
  with `asyncio.ensure_future` and keeps the task. Stop cancels it.
- Scene calls are synchronous and run on the main thread. No `await` happens inside an
  undo group: `atomic_undo_group` opens and closes it within one synchronous call.
- Network I/O is asynchronous (aiohttp). `run_python` and scene tools are not: a slow
  one blocks the main thread while it runs.

## Composition root

`kit/extension.py` supplies the Kit pieces, `app/connection.py` connects and closes, and
`app/compose.py` wires the rest:

1. On startup the extension creates the approval gate, the chat controller and the
   window, so the window shows even if the agent cannot start. In an app without an interface
   it creates only the controller, with `LogView`: `kit/_window_setting.py` decides, from the
   setting `/exts/orlandodorival.lm_chat/window` and what the app has. The modules that import
   `omni.ui` (`kit/window.py`, `kit/settings.py`, `kit/approval.py`, `kit/problems.py`, `kit/menu.py`, `kit/live.py`)
   are then not imported, and `build_services`
   gets no gate, so the rule of the settings answers in its place.
   With a window, `kit/menu.py` adds its entry to Omniverse's menu Window, if the app has that menu.
   It also creates `LiveController`, and turns the MCP server for the open stage on if the settings say so.
   If that fails, only its tab in the settings of the window says why. With no window, other AIs can only read.
2. `Connection` then runs `DefaultServiceFactory.build` in a task on Kit's loop. It loads the
   settings (`app/environment.py`: the file, then the `LM_CHAT_` variables over it and the saved keys, as in
   the CLI) and calls `build_services` with Kit's scene gateway,
   Python executor, approval gate and the tools about Omniverse itself (`tools/app_tools.py`, over
   `kit/function_catalog.py`, `function_runner.py`, `scene_view.py` and `stage_files.py`). `build_services` creates the provider (API key:
   environment variable first, then `app/provider_keys.py`, then the settings file), the gate if it gets none (`RuleApproval`, with the
   rule of the setting `approval_without_window`), picks the model, and creates the tools (scene
   tools, `run_python` unless the settings turn it off (`allow_python`) or there is no gate to ask, and the tools of every
   enabled MCP server, which start here unless `use_mcp_servers` is off), the system prompt that goes with
   them and the real
   `ToolCallingAgentLoop`, with the `ActivityRecord` around it unless the settings turn it off.
   The setting `stage_changes` goes with the graph to `ChatController.attach`, which gives it to the
   `SessionApproval` of the gate: it decides before the user is asked.
   `McpHub` goes on trying to start a server that fails: when it runs, the next turn gets a new
   loop with its tools too. It is the same with one that is slow: a host where a person waits gives `build_services` a
   limit, `mcp_grace_s`, and what is not ready by then goes on starting next to the chat. The status says so after
   "Ready", and `Connection` hears from the hub when that start ends. A failure to build
   closes what was built and shows "Not connected: …" in the window status, and a card; it is not raised.
   The settings are read once. Before each message, `Connection` asks `SettingsInUse` (`app/settings_in_use.py`) whether
   the files changed. Limits and lower permissions go over the same connection (`Services.with_settings`). Another model
   or other MCP servers mean step 2 again, and the message waits for it. More permission waits for the next start, or for
   `Connection.apply_click`, which is only for the click of the user in the settings of the window. The CLI does the same
   with `StageSession.change_settings`, and the MCP server for a file with `FileServerInUse`.
3. If the server of the model is not there, `Connection` tries step 2 again in the background, and
   at once when the user sends a message. The model comes before the MCP servers, so such a try is one
   request and starts no process.
   A profile with a `default_model` gives a graph without asking anybody (`Services.unasked`), so `Connection` then
   asks the server (`StatusProbe.unreachable`) before the window says "Ready", and again while nobody answers. The
   graph stays, and messages go out meanwhile.
   `app/problems.py` turns each error into a `Problem`: a sentence, the details, the tab of the settings that can
   help and what "Try again" does. `ChatController` says which ones there are now, and `kit/problems.py` draws them.
   A message that is sent again takes along what its earlier tries changed (`agent/earlier_tries.py`).
4. When the extension is disabled it cancels the running turn, denies any open approval
   prompt and any question of another AI, closes the window, and awaits the end of the MCP server for the
   open stage, `McpHub.aclose` and `ChatProvider.aclose` in a task on Kit's loop.
5. When Kit exits, the extension listens for Kit's pre-shutdown event. It gives the
   release a bounded time, then kills any MCP server still running by its PID and
   process handle (`tools.mcp.kill_all_now`), never by process name.

The setting `/exts/orlandodorival.lm_chat/connectOnStartup` (default true) runs step 2, and reads the switch of the
MCP server, at startup. The Kit tests turn it off and call `LMChatExtension.connect` themselves.

## Where the tests are

| What | Where | Runs in |
|---|---|---|
| Import rules, contracts | `tests/v2/test_import_boundaries.py`, `test_import_isolation.py`, `test_contracts.py` | pytest, CI |
| Provider adapters against local HTTP test servers | `tests/v2/providers/` | pytest, CI |
| Scene reads and `UsdSceneGateway` on usd-core | `tests/v2/scene/` | pytest, CI |
| Agent loop with scripted fake providers, and the tool executor | `tests/v2/agent/` | pytest, CI |
| Scene tools, `run_python` lint, MCP against a fake stdio server | `tests/v2/tools/` | pytest, CI |
| Settings, also those that change while LM Chat is open, history, atomic files, `build_services` with a scripted provider, the logic of the chat window and of the settings panel with recording views, its questions and which clicks count, connecting to a model that comes and goes, and the cards about errors | `tests/v2/app/` | pytest, CI |
| CLI end to end: usd-core stage file, real loop, terminal approvals, undo, saving, `--json`, and `python -m` against a local HTTP server | `tests/v2/cli/` | pytest, CI |
| MCP server through the SDK's client, in memory and as a stdio process | `tests/v2/mcp_server/` | pytest, CI |
| MCP server for the open stage, over real sockets, and through the SDK's client; its questions, switch and token | `tests/v2/live_server/`, `tests/v2/app/test_live_settings.py` | pytest, CI |
| Prompt injection and approval bypass, with a scripted model that obeys every injected instruction | `tests/v2/security/` | pytest, CI |
| Evaluation harness, with scripted models | `tests/v2/evals/` | pytest, CI |
| When there is a window | `tests/v2/test_kit_window_setting.py` | pytest, CI |
| What the window draws of a chat, its answers without their Markdown, its folded lines and how many widgets they take; where the tabs and the buttons of the settings go; its colors | `tests/v2/test_kit_transcript.py`, `test_kit_markdown.py`, `test_kit_plan.py`, `test_kit_settings_plan.py`, `test_kit_sight.py`, `test_kit_display.py`, `test_kit_theme.py` | pytest, CI |
| Extension, window and approval card (real loop; scripted provider and recording tools) | `kit/tests/test_smoke.py` | Kit, local |
| The extension without its window | `kit/tests/test_no_window.py` | Kit, local |
| End to end: scripted provider, real loop, `KitSceneGateway`, approval | `kit/tests/test_acceptance.py` | Kit, local |
| `KitSceneGateway` commands, undo and rollback | `kit/tests/test_scene_gateway.py` | Kit, local |
| Scene editing through `apply_scene_ops`, with undo | `kit/tests/test_editing.py` | Kit, local |
| Saved chats in the window | `kit/tests/test_history.py` | Kit, local |
| How the window looks: header, folded lines, the user's card, the card of a question, the prompt, and 320 points of width | `kit/tests/test_window.py` | Kit, local |
| The settings page: tabs, fields, the second click, keys that do not stay behind, and a question of the chat | `kit/tests/test_settings.py` | Kit, local |
| The cards about errors, and "Try again" | `kit/tests/test_problems.py` | Kit, local |
| The MCP server for the open stage: questions, switch and closing | `kit/tests/test_live_server.py` | Kit, local |
| The tools about Omniverse itself, over its real lists, settings, undo stack and files | `kit/tests/test_app_tools.py` | Kit, local |
| `KitPythonExecutor` (stdout, one undo step, `sys.exit`) | `kit/tests/test_python_executor.py` | Kit, local |
