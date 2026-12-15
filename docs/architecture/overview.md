# LM-Chat v2: architecture overview

This page shows the v2 layers, how data flows through them, and what happens in one
turn. The decision behind it is [ADR-006](ADR-006-core-v2.md). Paths are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/` unless they start with `tests/`.

## Layers

One Kit extension, one Python package, six layers. A layer may import only the layers
listed for it.

| Layer | Holds | May import |
|---|---|---|
| `domain/` | Frozen values (`Message`, `ToolCall`, `ToolResult`, `SceneOp`s), the `StreamEvent` union, the `LMChatError` hierarchy. Standard library only. | nothing |
| `providers/` | `ChatProvider` port; `OpenAICompatProvider`, `AnthropicProvider` (aiohttp). | `domain` |
| `scene/` | `SceneGateway` port; pxr read helpers; `UsdSceneGateway` (usd-core, for tests). | `domain` |
| `tools/` | `Tool` port; scene tools, `run_python`, the MCP client (`McpHub`). | `domain`, `scene` |
| `agent/` | `AgentLoop` and `ApprovalGate` ports; `ToolCallingAgentLoop`; UI events. | `domain`, `providers`, `scene`, `tools` |
| `kit/` | The single `IExt` and composition root, the omni.ui window, `KitApprovalGate`, `KitSceneGateway`, `KitPythonExecutor`, `atomic_undo_group`, settings and history stores (stubs on `develop`). | everything |

Pull request #163 (open) adds a seventh layer, `app/`, that may import `domain`,
`providers`, `scene`, `tools` and `agent`, and that `kit/` builds on. It holds the
settings and history stores and the Kit-free composition of the agent graph.

Two more rules: only `kit/` imports `omni` or `carb`, and only `scene/` imports `pxr`.
`tests/v2/test_import_boundaries.py` checks the table and both rules on the source of
every module. `tests/v2/test_import_isolation.py` imports the non-Kit layers in a clean
interpreter without Kit.

## Data flow

```mermaid
flowchart TD
    User(["User"])

    subgraph KIT["kit/ (only layer that imports omni and carb)"]
        Window["ChatWindow and ChatController<br/>kit/window.py"]
        Gate["KitApprovalGate<br/>kit/approval.py"]
        KitScene["KitSceneGateway<br/>kit/scene_gateway.py"]
        Executor["KitPythonExecutor<br/>kit/python_executor.py"]
        UndoGroup["atomic_undo_group<br/>kit/undo.py"]
    end

    subgraph AGENT["agent/"]
        Agent["ToolCallingAgentLoop"]
    end

    subgraph PROVIDERS["providers/"]
        Adapter["OpenAICompatProvider or AnthropicProvider"]
    end

    subgraph TOOLS["tools/"]
        ReadTools["READ: scene_snapshot, describe_prim, find_prims"]
        ApplyOps["WRITE: apply_scene_ops"]
        RunPython["EXTERNAL: run_python"]
        McpTools["EXTERNAL: mcp__server__tool"]
    end

    LLM[("Model endpoint<br/>LM Studio, Ollama, OpenAI, Gemini, Anthropic")]
    McpServers[["MCP server subprocesses (stdio)"]]
    Stage[("Open USD stage")]

    User -->|"prompt, Send or Stop"| Window
    Window -->|"run_turn(history, user message)"| Agent
    Agent -->|"ChatRequest with tool specs"| Adapter
    Adapter -->|"HTTP request, streamed response"| LLM
    Adapter -->|"deltas, then Done or StreamError"| Agent
    Agent -->|"AgentEvents"| Window
    Agent -->|"WRITE or EXTERNAL call"| Gate
    Gate -->|"prompt"| User
    Gate -->|"APPROVED or DENIED"| Agent
    Agent -->|"READ call, or approved call"| ReadTools
    Agent --> ApplyOps
    Agent --> RunPython
    Agent --> McpTools
    ReadTools --> KitScene
    ApplyOps -->|"SceneOp batch"| KitScene
    KitScene --> UndoGroup
    RunPython --> Executor
    Executor --> UndoGroup
    UndoGroup -->|"Kit commands, one undo step"| Stage
    KitScene -->|"reads"| Stage
    McpTools -->|"JSON-RPC over stdio"| McpServers
```

What the diagram does not show:

- `domain/` is used by every layer.
- At the start of each turn the loop puts a bounded scene snapshot in the system
  message (`SceneGateway.snapshot`, default limits in `domain/scene.py`: 200 prims,
  depth 6).
- READ calls skip the gate. WRITE and EXTERNAL calls run only after `APPROVED`.

## One turn

```mermaid
sequenceDiagram
    actor User
    participant Window as ChatWindow / ChatController
    participant Agent as ToolCallingAgentLoop
    participant Provider as ChatProvider
    participant Gate as KitApprovalGate
    participant Tool as apply_scene_ops
    participant Scene as KitSceneGateway
    participant Undo as omni.kit.undo

    User->>Window: type a prompt, press Send
    Window->>Agent: run_turn(history, user message) in an asyncio task
    Agent->>Scene: snapshot(limits) for the system message
    Agent->>Provider: stream(ChatRequest with tools)
    Provider-->>Agent: TextDelta and ReasoningDelta events
    Agent-->>Window: deltas, rendered as they arrive
    Provider-->>Agent: Done, assistant message with tool calls
    Agent->>Tool: preview(arguments)
    Agent->>Gate: request(ApprovalRequest)
    Gate->>User: prompt with tool, effect and preview
    alt user approves
        User-->>Gate: Approve
        Gate-->>Agent: APPROVED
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
    else user denies or closes the prompt
        User-->>Gate: Deny
        Gate-->>Agent: DENIED, the call does not run
    end
    Agent-->>Window: ToolCallFinished(result)
    Agent->>Provider: next round, with the tool results
    Provider-->>Agent: Done, final answer
    Agent-->>Window: TurnFinished(COMPLETED, new messages)
    Window->>Window: append the new messages to the history
```

The same turn with a READ tool skips `preview` and the gate. With `run_python`, the tool
calls `KitPythonExecutor`, which runs the code inside `atomic_undo_group`.

## Rules the loop follows

From the `AgentLoop` contract (`agent/loop.py`) and `ToolCallingAgentLoop`
(`agent/tool_calling_loop.py`):

- Tool calls of one round run one after another, in the order the model sent them.
- Budgets (`AgentBudgets`) are counted separately: tool rounds, repairs (rounds with
  at least one invalid call) and calls per round. When `max_tool_rounds` or
  `max_repairs` runs out, the loop makes one final request with no tools and ends with
  `TOOL_BUDGET_EXHAUSTED` or `REPAIR_BUDGET_EXHAUSTED`.
- A `StreamError` ends the turn with `PROVIDER_ERROR` and the messages so far.
- The last event is always `TurnFinished`, unless the turn is cancelled. Then
  `CancelledError` propagates, no `TurnFinished` is sent, and the history does not
  change. Scene changes already applied stay applied and can be undone.
- `TurnFinished.new_messages` is the only way the history grows.

## Threading

- Everything runs on Kit's main thread and Kit's asyncio loop.
- omni.ui callbacks have no running loop, so `ChatController.submit` starts the turn
  with `asyncio.ensure_future` and keeps the task. Stop cancels it.
- Scene calls are synchronous and run on the main thread. No `await` happens inside an
  undo group: `atomic_undo_group` opens and closes it within one synchronous call.
- Network I/O is asynchronous (aiohttp). `run_python` and scene tools are not: a slow
  one blocks the main thread while it runs.

## Composition root

`kit/extension.py` builds the object graph:

1. On startup it creates the approval gate, the chat controller and the window, so the
   window shows even if the agent cannot start.
2. `DefaultServiceFactory.build` then runs in a task on Kit's loop: settings, provider,
   scene gateway, tools (scene tools, `run_python`, MCP tools), model choice, agent loop.
   A failure is shown in the window status, not raised.
3. On shutdown it cancels the running turn, denies any open approval prompt, destroys
   the window, and schedules `McpHub.aclose` and `ChatProvider.aclose` on Kit's loop.

Step 2 is in progress for 2.0.0: it reads settings through `SettingsStore`, which still
raises `NotImplementedError` on `develop`. The Kit smoke tests call
`LMChatExtension.connect` with a fake factory instead. Pull request #163 (open) adds a
Kit-free `app/` layer (settings, history, and `build_services` in `app/compose.py`)
between `agent/` and `kit/`, and moves the settings and history stores there.

## Where the tests are

| What | Where | Runs in |
|---|---|---|
| Import rules, contracts | `tests/v2/test_import_boundaries.py`, `test_import_isolation.py`, `test_contracts.py` | pytest, CI |
| Provider adapters against local HTTP test servers | `tests/v2/providers/` | pytest, CI |
| Scene reads and `UsdSceneGateway` on usd-core | `tests/v2/scene/` | pytest, CI |
| Agent loop with scripted fake providers | `tests/v2/agent/` | pytest, CI |
| Scene tools, `run_python` lint, MCP against a fake stdio server | `tests/v2/tools/` | pytest, CI |
| Extension, window and approval prompt with a fake agent graph | `kit/tests/test_smoke.py` | Kit, local |
| `KitSceneGateway` commands, undo and rollback | `kit/tests/test_scene_gateway.py` | Kit, local |
| `KitPythonExecutor` (stdout, one undo step, `sys.exit`) | `kit/tests/test_python_executor.py` | Kit, local |
