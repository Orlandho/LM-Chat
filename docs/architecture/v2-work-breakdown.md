# LM-Chat v2: work breakdown

This document splits the v2 core (see `ADR-006-core-v2.md`) into five pieces that can
be built in parallel. It starts from the commit that adds the contracts. The target is
to have everything ready for review on **2026-12-21**.

Paths below are relative to `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`
(written `pkg/`), unless they start with `tests/`, `docs/` or `config/`.

## Rules for every piece

1. **Ownership.**
   - Edit only the files your piece owns. Everything else is read-only.
   - New files go under paths your piece owns.
   - Tests go under your own `tests/v2/<area>/` package, which you create along with
     its `__init__.py`.
2. **Frozen contracts.** These files are frozen:
   - `pkg/domain/**`
   - `pkg/providers/base.py`
   - `pkg/scene/gateway.py`
   - `pkg/tools/base.py`
   - `pkg/agent/approval.py`, `pkg/agent/events.py`, `pkg/agent/loop.py`

   In addition, the public signatures in every skeleton file are frozen.
   - Fill in the bodies, and add private helpers if you need them.
   - If a contract has to change, stop. Send the proposed diff and the reason to the
     coordinator. The change lands on the contracts branch, ADR-006 and this
     document are updated, and every piece rebases.
3. **Import rules.**
   - No `omni`/`carb` outside `pkg/kit/`, and no `pxr` outside `pkg/scene/`.
   - The layer table in ADR-006 applies.
   - `tests/v2/test_import_boundaries.py` fails if you break either rule.
4. **Quality bar for every new file.**
   - SPDX header with `Apache-2.0`.
   - Full type hints (Python 3.11).
   - Short English docstrings.
   - `ruff check`, `ruff format --check` and `pyright` must be clean. Install the tools
     in a throwaway venv, never in the repo `.venv`.
5. **Test runs.** Run pytest with `HOME` and `USERPROFILE` pointed at a temporary
   directory, and with `--basetemp` outside the repo. The v1 logger writes to the
   home directory.
6. **No v1 imports.** v2 code never imports `logic`, `core`, `ui`, `mcp` or the
   top-level `extension` module.

## Contract map

| Port (frozen file) | Implementations | Piece |
|---|---|---|
| `ChatProvider` (`providers/base.py`) | `OpenAICompatProvider`, `AnthropicProvider` | (a) |
| `SceneGateway` (`scene/gateway.py`) | `UsdSceneGateway`, `KitSceneGateway` | (b) |
| `Tool` (`tools/base.py`) | scene tools, `RunPythonTool`, MCP tools | (c) |
| `CodeExecutor` (`tools/run_python.py`) | `KitPythonExecutor` | (c) |
| `AgentLoop` (`agent/loop.py`) | `ToolCallingAgentLoop` | (c) |
| `ApprovalGate` (`agent/approval.py`) | `KitApprovalGate` | (d) |
| `SettingsStore`, `HistoryStore` (`app/settings.py`, `app/history.py`, Kit-free; #163) | same files | (e) |

## Order

| Phase | Work | Depends on |
|---|---|---|
| 0 | Contracts, skeleton, contract tests, this document | done |
| 1 (start now, parallel) | (a) entire piece; (b) usd-core part; (c) with fakes; (d) window, approval gate and Kit test harness, with fakes; (e) ports of settings and history | contracts only |
| 2 | (d) composition root wiring real (a), (b), (c); Kit-side tests of (b) and (c) run in (d)'s harness; cutover (see ADR-006) by (d) with (e) | phase 1 |
| 3 | (e) deletes v1, updates tests and CI; release 2.0.0 | phase 2 |

---

## (a) Providers

**Owns:**
- `pkg/providers/openai_compat.py`, `pkg/providers/anthropic.py`
- new `pkg/providers/presets.py`, new private `pkg/providers/_sse.py` and `pkg/providers/_http.py`
- `tests/v2/providers/**`

**Consumes:** `domain`, `providers/base.py`. Nothing from other pieces.

**Produces:**
- `OpenAICompatProvider`, `AnthropicProvider`
- `PRESETS`: name to `ProviderConfig` defaults:
  - LM Studio `http://localhost:1234/v1`
  - Ollama `http://localhost:11434/v1`
  - OpenAI `https://api.openai.com/v1`
  - Gemini `https://generativelanguage.googleapis.com/v1beta/openai`
  - Anthropic `https://api.anthropic.com/v1`

**OpenAI-compatible request mapping:**
- SYSTEM becomes `messages[0]` with role `system`.
- Assistant `tool_calls` become
  `[{id, type: "function", function: {name, arguments}}]`.
- A TOOL message becomes role `tool` with `tool_call_id`.
- Tools become `{"type": "function", "function": {name, description, parameters}}`.
- `temperature` and `max_tokens` are sent only when set.

**OpenAI-compatible stream mapping:**
- `delta.content` becomes `TextDelta`.
- `delta.reasoning_content`, or `delta.reasoning` where a server uses that name,
  becomes `ReasoningDelta(index=0)`.
- `delta.tool_calls[i]` becomes `ToolCallDelta(index=i, ...)`.
- `finish_reason` maps as follows: `stop` to STOP, `tool_calls` to TOOL_CALLS,
  `length` to LENGTH, `content_filter` to REFUSAL, anything else to OTHER.
- The stream ends at `data: [DONE]`. Read usage when the server sends it.

**Anthropic request mapping:**
- The first SYSTEM message becomes the top-level `system`.
- Consecutive TOOL messages merge into one user turn of `tool_result` blocks, with
  `is_error` when it applies.
- Assistant tool calls become `tool_use` blocks, with `input` parsed from
  `arguments_json` (`{}` when it is invalid).
- Reasoning blocks that have a signature become `thinking` blocks with the signature
  unchanged. Blocks without a signature are dropped.
- `max_tokens` is always sent, with an adapter default when it is None.
- Headers are `x-api-key` and `anthropic-version`. Pin the version the docs give when
  you implement this.

**Anthropic stream mapping:**
- The events are `message_start`, then `content_block_start`, `content_block_delta`
  and `content_block_stop` for each block, then `message_delta`, `message_stop`,
  `ping` and `error`.
- `text_delta` becomes `TextDelta`.
- `input_json_delta` becomes `ToolCallDelta` (the call `id` and `name` come from
  `content_block_start`).
- `thinking_delta` and `signature_delta` become `ReasoningDelta` (`signature` set).
- `stop_reason` maps as follows: `end_turn` and `stop_sequence` to STOP, `tool_use` to
  TOOL_CALLS, `max_tokens` to LENGTH, `refusal` to REFUSAL, anything else to OTHER.

**Errors**

Each failure becomes a `StreamError`, or a `ProviderError` for `list_models`:

| Failure | Kind | Retryable |
|---|---|---|
| HTTP 401 or 403 | AUTH | no |
| HTTP 404 | NOT_FOUND | no |
| HTTP 400 or 422 | BAD_REQUEST, or CONTEXT_LENGTH when the body says so; with 400, REFUSAL when the body says that a content filter stopped the prompt | no |
| HTTP 429 | RATE_LIMIT | yes |
| HTTP 5xx or 529 | SERVER, or CONTEXT_LENGTH (not retryable) when the body says outright that the prompt did not fit | yes |
| Connection error | NETWORK | yes |
| Timeout | TIMEOUT | yes |
| Malformed SSE or JSON | PROTOCOL | no |

Adapters do not retry by themselves. Never include the key or auth headers in
messages, logs or `repr`.

**Acceptance tests** (`tests/v2/providers/`, aiohttp `TestServer`, both adapters):

1. A text stream gives `TextDelta`s, then one `Done` whose `message.content` equals
   the joined deltas.
2. A tool call split across chunks gives exact `Done.message.tool_calls`. Anthropic
   arguments arrive through `input_json_delta`.
3. Reasoning: OpenAI `reasoning_content`, and an Anthropic thinking signature that
   round-trips unchanged into the next request body.
4. Request bodies:
   - SYSTEM placement;
   - tool-result grouping (Anthropic);
   - `temperature` omitted when None;
   - `max_tokens` always present (Anthropic).
5. 401, 429, 500, connection refused, timeout and malformed SSE each give exactly one
   `StreamError`, and `stream` never raises.
6. `aclose()` in mid-stream closes the response, and the server sees the disconnect.
7. `list_models` works for both adapters and raises `ProviderError` on failure.
8. A sentinel key never appears in `repr`, events or captured logs.

---

## (b) Scene

**Owns:**
- `pkg/scene/usd_read.py`, `pkg/scene/usd_network.py`, `pkg/scene/usd_values.py`,
  `pkg/scene/usd_gateway.py`
- `pkg/kit/scene_gateway.py`, `pkg/kit/undo.py`
- `tests/v2/scene/**`, `pkg/kit/tests/test_scene_gateway.py`

**Consumes:** `domain`, `scene/gateway.py`, Kit SDK.

**Produces:**
- `UsdSceneGateway`, the usd-core test double for everyone else.
- `KitSceneGateway`.
- `atomic_undo_group`, also used by (c).
- `build_snapshot`, `describe_prim`, `find_prims`, `to_vec3d`, `coerce_attribute_value`.

**Reuse.** Port the following from branch `fix/lmchat-execution-integrity`, file
`exts/orlandodorival.lm_chat/logic/usd_controller.py`:

- The command wrappers `create_prim`, `transform_prim` (with `_to_gf_vec3d`),
  `bind_material`, `group_prims`, `set_prim_attribute` (which passes `prev`) and
  `delete_prims`.
- The undo handling: `_begin_undo_group`, `_end_undo_group` and
  `_rollback_undo_group`, which compare the undo stack before and after.

While porting:
- Replace dict results with exceptions.
- Remove the "simulated" success paths when `omni` is missing.
- Remove mock detection.

**Mapping from op to Kit command.** Signatures are from Kit SDK
`exts/omni.usd/omni/usd/commands/usd_commands.py`:

| `SceneOp` | Kit command and arguments |
|---|---|
| `CreatePrim` | `CreatePrimWithDefaultXform(prim_type, prim_path, select_new_prim=False)` |
| `DeletePrims` | `DeletePrims(paths=[...])` |
| `SetTransform` | `TransformPrimSRT(path, new_translation, new_rotation_euler, new_scale)` with `Gf.Vec3d` values from `scene.usd_values.to_vec3d` |
| `SetAttribute` | `ChangeProperty(prop_path=f"{path}.{name}", value, prev)` with `value` from `coerce_attribute_value` |
| `BindMaterial` | `BindMaterial(prim_path, material_path)` |
| `GroupPrims` | `GroupPrims(prim_paths=[...])`; report the new group path in `ApplyResult.created_paths` |
| `MovePrim` | `MovePrim(path_from, path_to)` |

**Requirements:**

- **Kit `apply`:**
  - Runs on the main thread, with every command inside `atomic_undo_group()` and no
    `await` between them.
  - Both `(False, _)` and an exception count as a failure. On failure, roll back and
    raise `SceneApplyError(index, reason, rolled_back=...)`.
  - An empty batch does not touch the undo stack.
- **usd-core `apply`:** save the root layer with `ExportToString()` before the batch.
  On failure, restore it with `ImportFromString()`.
- **Snapshot:**
  - Depth-first from `limits.root`; set `truncated` when a limit cuts the traversal.
  - `translate` comes from an authored `xformOp:translate`.
  - Selection comes from the `omni.usd` selection in Kit only.
- **Optional:** add `types-usd` stubs to the lint venv if they let pyright check
  `scene/`. Agree it with (e) for CI.

**Acceptance tests:**

- usd-core (`tests/v2/scene/`; skip when `pxr` is missing, but CI installs `usd-core`):
  - Each op on an in-memory stage.
  - A batch that fails at op *k* leaves `ExportToString()` identical to before, with
    `rolled_back=True`.
  - Snapshot order, limits and truncation.
  - `describe_prim`, plus `PrimNotFoundError`.
  - `find_prims` filters and limit.
  - An empty batch is a no-op.
- Kit (`pkg/kit/tests/test_scene_gateway.py`, in (d)'s harness):
  - Each op runs through its command.
  - One `omni.kit.undo.undo()` reverts a whole successful batch.
  - A failing batch leaves the stage and the undo stack length unchanged.
  - A command returning `(False, None)` raises `SceneApplyError`.

---

## (c) Agent and tools

**Owns:**
- `pkg/agent/tool_calling_loop.py`
- `pkg/tools/scene_tools.py`, `pkg/tools/run_python.py`, `pkg/tools/mcp.py`
- new `pkg/tools/_mcp_*.py`
- `pkg/kit/python_executor.py`
- `tests/v2/agent/**`, `tests/v2/tools/**`, `pkg/kit/tests/test_python_executor.py`

**Consumes:**
- `ChatProvider`: use a scripted fake in tests, not piece (a).
- `SceneGateway`: a fake, or `UsdSceneGateway` once (b) lands it.
- `ApprovalGate`: a fake.
- `atomic_undo_group`, from (b).

**Produces:** `ToolCallingAgentLoop`, `make_scene_tools`, `RunPythonTool`, `lint`,
`KitPythonExecutor`, `McpHub`.

**Requirements:**

- **Loop.**
  - Follows the `AgentLoop.run_turn` contract.
  - The system message is `settings.system_prompt` plus a compact snapshot, bounded
    by `settings.snapshot_limits`.
  - Budgets work as documented in `AgentBudgets`:
    - a tool round is a response that requests tools;
    - a repair is a tool round with at least one invalid call (bad JSON, unknown
      tool, `ToolArgumentError`).
  - When either budget is exhausted, make one final request with `tools=()`.
- **Approval.**
  - The loop enforces it: READ calls never ask; WRITE and EXTERNAL calls ask first.
  - `DENIED` produces `ToolResult(is_error=True)` with a clear "denied by the user"
    text, and is not a repair.
- **Untrusted output.**
  - EXTERNAL results get `trusted=False`, and their content is wrapped in a fixed
    untrusted-data envelope.
  - Document the envelope format in the module docstring.
- **Tool exceptions.**
  - Exceptions other than `ToolError` are logged with a traceback and returned as a
    generic error result.
  - `asyncio.CancelledError` always propagates.
- **Scene tools.**
  - The READ tools are `scene_snapshot`, `describe_prim` and `find_prims`.
  - The WRITE tool is `apply_scene_ops`, with `{"ops": [{"action": "create_prim", ...}, ...]}`
    mapped to `SceneOp`s.
  - `SceneApplyError` becomes a `ToolExecutionError` naming the failed index and
    whether it was rolled back.
- **`run_python`.**
  - Its effect is EXTERNAL. `preview` returns the code plus the `lint` warnings.
  - `KitPythonExecutor` runs the code inside `atomic_undo_group()`, with globals
    `{omni, stage}`, and captures stdout.
  - Do not port the v1 AST allowlist or the cooperative transformer. The module
    docstring says "not a sandbox".
- **MCP.**
  - Use the stdio transport with newline-delimited JSON-RPC.
  - It must also work with servers that use the older `initialize` handshake, which
    is most servers deployed today. Detect which kind of server you are talking to
    and fall back as the spec's backward-compatibility section describes.
  - Tool names are `mcp__<server>__<tool>`, cleaned up to match the `ToolSpec` name
    pattern.
  - Descriptions are untrusted.
  - `aclose` terminates each subprocess through its own process handle, never by
    process name.

**Acceptance tests:**

- Agent, with a fake provider:
  1. A plain answer ends with COMPLETED.
  2. One tool round, then an answer.
  3. Exhausting `max_tool_rounds` triggers a final request with no tools and ends
     with TOOL_BUDGET_EXHAUSTED.
  4. Repairs are counted separately from tool rounds. With `max_repairs=2`, two
     invalid rounds then a valid one ends COMPLETED; three invalid rounds end with
     REPAIR_BUDGET_EXHAUSTED.
  5. READ calls never reach the gate. WRITE and EXTERNAL calls do. A `DENIED` call
     is not executed.
  6. A `StreamError` ends the turn with PROVIDER_ERROR and the partial messages.
  7. Cancelling propagates and emits no `TurnFinished`.
  8. Calls over `max_calls_per_round` are not executed.
  9. The envelope is applied to EXTERNAL output only.
  10. The event order is correct.
- Scene tools: argument validation and op mapping, against `UsdSceneGateway` or a
  fake.
- MCP, against a small stdio server script that the test runs with
  `sys.executable`:
  - list the tools and call one;
  - a server crash gives `ToolExecutionError`;
  - `aclose` leaves no child process.
- Kit (`pkg/kit/tests/test_python_executor.py`): stdout is captured, the run is one
  undo step, and an exception is reported in `ExecutionOutcome.error`.

---

## (d) Kit and UI

**Owns:**
- `pkg/kit/extension.py`
- new `pkg/kit/window.py`, new `pkg/kit/approval.py` (`KitApprovalGate`)
- `pkg/kit/tests/__init__.py`, `pkg/kit/tests/test_smoke.py`
- new `scripts/run_kit_tests.ps1`
- `config/extension.toml` and `pkg/__init__.py`, at cutover only, together with (e)

**Consumes:** every port, plus (e)'s stores.

**Requirements:**

- **One `IExt`, with no aliases.** At cutover, `config/extension.toml` lists two
  python modules:
  - `orlandodorival.lm_chat.kit.extension`, for the `IExt`;
  - `orlandodorival.lm_chat.kit`, so omni.kit.test discovers `...kit.tests`.

  The package `__init__` imports nothing, so non-Kit imports of v2 keep working.
  Version 2.0.0.
- **Composition order:** settings, provider, scene gateway, tools, approval gate,
  loop, window.
- **Shutdown:**
  - Cancel the running turn task.
  - Close the window.
  - Await `McpHub.aclose()` and `ChatProvider.aclose()`; schedule them on Kit's loop.
- **Async.**
  - omni.ui callbacks have no running loop. Start turns with
    `asyncio.ensure_future(...)` and keep the task, so Stop can cancel it.
  - Never block the main thread.
- **omni.ui.** Use the real APIs in the Kit SDK (`exts/omni.ui/omni/ui/_ui.pyi`):
  - The class is `CollapsableFrame`, not "CollapsibleFrame".
  - `ScrollingFrame.scroll_y_max` is read-only.
- **`KitApprovalGate`.**
  - Shows the tool name, effect and `summary`, with the arguments available on
    demand.
  - EXTERNAL calls always ask. A "remember for this session" option is allowed for
    WRITE calls only.
  - Closing the prompt counts as `DENIED`.
- **Rendering.** Show untrusted tool output (`trusted=False`) as untrusted.
- **Smoke test.** Run `kit.exe --no-window` with `omni.kit.test` enabled and
  `--/exts/omni.kit.test/testExts/0='orlandodorival.lm_chat'`, plus `--ext-folder`
  for the repo's `exts`. Use the `tests-*.bat` launchers in the Kit SDK as the
  template, with a temporary `--portable-root`.

**Acceptance tests** (Kit, `omni.kit.test.AsyncTestCase`):
1. The extension starts once and shows exactly one window.
2. Shutdown leaves no pending tasks and no MCP child processes.
3. A prompt round-trips through a fake provider that a test hook injects.
4. A WRITE call opens the approval prompt.
5. The Kit tests of (b) and (c) pass in the same run.

---

## (e) Migration, deletion and CI

**Owns:**
- `pkg/app/settings.py`, `pkg/app/history.py`, `pkg/app/_files.py` (the Kit-free `app`
  layer, added in #163)
- `tests/v2/app/**`
- In phase 3:
  - `.github/workflows/**`, `requirements-test.txt`;
  - `pyproject.toml` (pytest section, after the repository hygiene branch lands);
  - `tests/conftest.py` and the v1 tests;
  - deleting `logic/`, `core/`, `ui/`, `mcp/` and `extension.py`;
  - README and CHANGELOG notes at release.

**Phase 1:**
- Port `SettingsStore` and `HistoryStore`. Both read the v1 files.
- Writes are atomic: write a temporary file, then replace.
- API keys: the first non-empty environment variable named in the profile
  (`api_key_env`) wins; the key stored in the file is the fallback.

**Phase 3:**
- Delete v1.
- Remove the meta-path mocks from `tests/conftest.py`.
- CI on Python 3.11 runs `ruff check`, `ruff format --check`, `pyright` and `pytest`,
  with `aiohttp` and `usd-core` installed.
- The Kit smoke test stays a local script, since the runners have no Kit SDK.

**Acceptance tests:**
- A v1 `settings.json` fixture, with placeholder keys only, loads into `AppSettings`.
  Assert that a key is present as a boolean; never print its value.
- History round-trips, including tool calls, tool results (with `trusted`) and
  reasoning signatures.
- v1 session files load.
- A failed write leaves the old file intact.
- CI is green.
- After deletion, `grep` finds no import of `logic`, `core`, `ui`, `mcp` or
  `extension`.

---

## What is salvaged from v1

| v1 module | Kept | Dropped | Goes to | Piece |
|---|---|---|---|---|
| `logic/chat_history.py` | JSON file per session; the `LM_CHAT_STORAGE_PATH` override; the `0o700` directory; `generate_title_from_prompt`; export and import as JSON; the v1 file reader | dict-based API; `print` error reporting | `pkg/app/history.py` | (e) |
| `logic/settings_manager.py` | provider list and defaults; custom models; MCP server entries; reading v1 `settings.json`; an API key from the environment or the file (v2 order: environment variable first, then the file) | execution/turbo modes (replaced by approval); cluster and VRAM managers (out of scope for 2.0) | `pkg/app/settings.py`; presets go to `pkg/providers/presets.py` (a) | (e), (a) |
| `logic/usd_inspector.py` | `find_prims_by_query` as `find_prims` | `_is_mock` fallbacks; `audit_missing_assets` and `get_layer_stack_status` (deferred; redesigned in LMCHAT-17 as the READ tools `audit_missing_assets` and `get_layer_stack`) | `pkg/scene/usd_read.py` | (b) |
| `logic/usd_context.py` | `get_stage_context_as_json` as `build_snapshot`; `get_prim_summary` as `describe_prim` | `_is_mock` fallbacks; JSON string output (now typed values) | `pkg/scene/usd_read.py` | (b) |
| `mcp/omni_mcp_registry.py` | stdio subprocess launch and JSON-RPC framing ideas | global registry; the hard-coded protocol version `2024-11-05`; unmarked output | `pkg/tools/mcp.py` | (c) |
| `logic/usd_controller.py` (fix branch) | command wrappers and undo grouping | `exec` sandbox, AST transformer, cooperative budgets, mock proxies | `pkg/kit/scene_gateway.py`, `pkg/kit/undo.py` | (b) |
| `core/policies.py` | the idea of redacting secrets in error text | the allowlist as a security boundary | `pkg/providers/_http.py` | (a) |
| `logic/inference_router.py`, `ui/*.py`, `extension.py` | layout and UX ideas only | everything else; it is rewritten | (a), (d) | (a), (d) |

## Open decisions (default applies unless the owner says otherwise)

1. **API key storage.** v1 stores keys in plain text in `settings.json`, with an
   environment fallback.
   - Default for 2.0: keep reading both, environment variable first, then the file.
     Prefer an environment variable name in new profiles. Restrict the file
     permissions. Implemented this way in #163.
   - Decision for: Orlando.
2. **MCP client.** A minimal in-house stdio client, or the official `mcp` Python SDK.
   - Default: the in-house client, unless the SDK installs cleanly into Kit's
     Python 3.11 without conflicts.
   - Decision for: (c).
3. **Remember WRITE approvals for the session.**
   - Default: offered, and off by default.
   - Decision for: (d).
