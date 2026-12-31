# lmchat-agent (TypeScript)

A command-line agent that streams answers from OpenAI, Anthropic or Gemini and calls tools
served by an MCP server. It mirrors the agent core of LM-Chat's Python extension.

What it shows:

- **Three native APIs, one event stream.** OpenAI Responses, Anthropic Messages and Gemini
  `streamGenerateContent`, through the official SDKs, translated to the same events.
- **Tool calls done fully.** Arguments split across chunks, parallel calls, and replay of
  what each API needs back: encrypted reasoning items, signed thinking blocks and thought
  signatures.
- **A bounded loop.** Limits on tool rounds, repairs, calls per round, time and output size.
- **MCP over stdio** with an approval step for tools that are not read-only.
- **Deterministic tests.** Provider streams are replayed from fixtures and recordings through an
  injected `fetch`; the MCP server in the tests is real.

**Status:**

- **Anthropic: works with the real API.** On 2026-12-22, `claude-haiku-5-5`, `claude-sonnet-5-6`
  and `claude-opus-5-6` each edited and saved a USD stage through LM-Chat's MCP server, in one
  full run per model, with `--approve-all`.
- **Gemini: works with the real API.** On 2026-12-24, `gemini-3.5-flash-lite` edited and saved a
  USD stage through LM-Chat's MCP server, in one run, with `--approve-all`. An earlier request,
  with a key that was not valid, was rejected with a 401
  ([PR #172](https://github.com/Orlandho/LM-Chat/pull/172) quotes the output).
- **OpenAI: no live call has succeeded yet.** It is checked against fixtures and a scripted provider.
- **A local model, `google/gemma-4-12b-qat` in LM Studio** (`--provider openai`,
  `OPENAI_BASE_URL` set to `http://localhost:1234/v1`): on 2026-12-21, at commit `9880be3`, it
  called `find_prims` and listed the seven cubes of the example stage correctly. It has saved
  an approved edit once, on the fifth approved attempt; the first four saved nothing.

[All the attempts at the edit](#live-edit-runs) are listed, failed ones included.

## Run

Needs Node 26.13 or later, which runs the TypeScript sources directly.

```bash
cd ts/agent
npm ci --ignore-scripts
export GEMINI_API_KEY=...   # or OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY

node src/bin.ts --provider gemini \
  --mcp "node tests/fixtures/stdio-server.ts" \
  "What is the weather in Paris?"
```

`npm run build` writes the compiled `lmchat-agent` command to `dist/`.

| Provider | Default model |
|---|---|
| `openai` | `gpt-6-luna` |
| `anthropic` | `claude-haiku-5-5` |
| `gemini` | `gemini-3.5-flash-lite` |

Use `--model` for another one, and `--help` for every option. Text goes to stdout and tool
activity to stderr; `--json` writes each event to stdout as one JSON line. Exit codes: 0
finished, 1 provider error, 2 usage or setup error, 3 a tool or repair budget ran out (the
partial answer is still printed), 130 aborted.

## Edit a USD stage with LM-Chat's MCP server

The agent can drive [LM-Chat's own MCP server](../../README.md#use-lm-chat-as-an-mcp-server),
which reads and edits one USD file. These commands run both on an example stage with a
**scripted fake provider**: no model, no key and no network. They need Python 3.11 to 3.14.

Run from the repository root. First, once:

```bash
# bash (Linux, macOS)
python3 -m venv .venv
.venv/bin/python -m pip install mcp==2.4.0 usd-core==26.11
npm --prefix ts/agent ci --ignore-scripts
npm --prefix ts/agent run build
```

```powershell
# PowerShell (Windows)
python -m venv .venv
.venv\Scripts\python.exe -m pip install mcp==2.4.0 usd-core==26.11
npm --prefix ts/agent ci --ignore-scripts
npm --prefix ts/agent run build
```

Start the fake provider in a second terminal, also at the repository root:

```bash
node ts/agent/tests/helpers/fake-provider.ts 8787
```

Then run the agent. It asks before the edit and before the save; answer `y` to both.

```bash
# bash
export GEMINI_API_KEY=fake GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787
node ts/agent/dist/bin.js --provider gemini \
  --mcp-env "PYTHONPATH=$PWD/exts/orlandodorival.lm_chat" \
  --mcp ".venv/bin/python -m orlandodorival.lm_chat.mcp_server --stage examples/stages/gemini_industrial_cell.usda --allow-writes --save-to ${TMPDIR:-/tmp}/cell-edited.usda" \
  "Put an orange crate next to the conveyor and save the stage"
```

```powershell
# PowerShell
$env:GEMINI_API_KEY = "fake"; $env:GOOGLE_GEMINI_BASE_URL = "http://127.0.0.1:8787"
node ts/agent/dist/bin.js --provider gemini `
  --mcp-env "PYTHONPATH=$PWD\exts\orlandodorival.lm_chat" `
  --mcp ".venv\Scripts\python.exe -m orlandodorival.lm_chat.mcp_server --stage examples/stages/gemini_industrial_cell.usda --allow-writes --save-to '$env:TEMP\cell-edited.usda'" `
  "Put an orange crate next to the conveyor and save the stage"
```

The result is `cell-edited.usda` in the system's temporary folder, with a cube at
`/World/Crate`; the example is not changed.
Without `--allow-writes` and `--save-to`, the server offers only its read tools, unless your LM Chat settings
allow changes.

To use a cloud model, set a real key and remove `GOOGLE_GEMINI_BASE_URL`. So far this has
worked with [Claude](#claude) and [Gemini](#gemini); no OpenAI call has succeeded yet.

- Quote a path with spaces inside `--mcp`: `--mcp "'C:\my venv\python.exe' -m ..."`.
- `--mcp-env` is needed because servers do not inherit your variables. Do not pass secrets
  in it: other processes can read a command line.
- If a server's first start is slow (an `npx` download, for example), raise the 30 s limit
  with `--mcp-timeout 300`.

## What limits the cost of a run

One run is one user turn. **No option limits it in dollars.** These limits hold:

- **Requests:** at most `--max-tool-rounds` + 1, so 9 by default. `--max-retries` (2) can
  repeat each one after an error.
- **Output of each request:** `--max-output-tokens`, with reasoning included. The default is
  32,000, because reasoning uses the same limit and a low one cuts off tool calls. On a server
  set with `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL`, such as LM Studio, it is 8,192, so that
  the prompt also fits in a small context.

With the defaults, output is at most 9 × 32,000 = 288,000 tokens without retries. At the
[prices](https://platform.claude.com/docs/en/about-claude/pricing) of 2026-12-21 that is $0.14
with `claude-haiku-5-5` ($0.50 per million; five times that for prompts over 100,000 tokens),
$2.88 with `claude-sonnet-5-6` ($10) and $5.76 with `claude-opus-5-6` ($20).

These do not limit it:

- **Input tokens.** Every request sends the whole conversation again, with each tool result (up
  to 60,000 characters) and earlier reasoning. The agent does not ask for prompt caching.
- **The token summary.** It only reports. "At least" means that the provider sent no final count.
  A Claude answer that is cut off midway counts with what was known by then; with OpenAI and
  Gemini, such a request can be billed without being counted. For Anthropic, the input count
  includes what was read from and written to a cache; `--json` also gives those parts, which
  have other prices.
- **Refusals and discarded answers.** Anthropic can bill both.

For a real cap, set a monthly
[spend limit](https://platform.claude.com/spending/spend-limits) for the key's workspace, or
the equivalent of your provider. For a cheap first run, use
`--max-tool-rounds 2 --max-retries 0 --max-output-tokens 8000`.

## Architecture

```text
cli.ts ── loop.ts ──┬── providers/ (openai, anthropic, gemini) ── official SDK ── fetch
                    ├── approval.ts
                    └── mcp.ts ── MCP server (stdio)
```

- `types.ts`: messages, stream events and the `ChatProvider` interface. A provider never
  throws; a failed request ends its stream with an `error` event.
- `providers/`: build each request and translate each stream. A turn's native items are kept
  and sent back unchanged, except for broken arguments (`replay.ts`).
- `loop.ts`: the turn. Defaults: 8 tool rounds, 2 repair rounds, 8 calls per round, 120 s
  per call and 60,000 characters per result. When a budget runs out, it makes one last
  request with tool calls disabled, so there is still an answer. Tools run only when the model
  stopped to call them, not after a refusal, a safety filter, a paused turn, an unknown stop
  reason or a stream that was cut off.
  - **The last request tells the model that it cannot call more tools**, in a short text of the
    agent's own. It is never inside a tool result, where a model can take it for a prompt
    injection. Claude gets it as a system message after the results (or as text in the user
    message, for models not documented to accept that); OpenAI and Gemini get it at the end of
    that request's system instructions. Seen live with [Claude](#claude) only.
  - **After a refusal or an abort, `turn_end` returns no messages**, so the declined turn does
    not stay in the caller's history, where it would usually be declined again. Tools that ran
    before are not undone. **The model does not know about them in the next turn, so it may
    repeat a write that already happened**; the `tool_result` events list what ran, so the
    caller can tell it. If an earlier turn is the cause, the caller has to remove it.
- `mcp.ts`: starts the servers (30 s limit per startup request, `--mcp-timeout`), names tools
  `mcp__<server>__<tool>` and calls them. `stdio.ts` ends a server's process tree on Windows.
- `replay.ts`: a call with broken arguments goes back to the provider with empty ones, because
  a server can refuse a history that it cannot parse. The stored messages keep the original.
- `schema.ts`: maps an MCP input schema to each provider's tool format.

## Safety

- A tool runs without asking only if its server declares `readOnlyHint: true`. Any other
  tool, including one with no hint, asks on an interactive terminal and is denied elsewhere,
  unless `--approve-all` is given. The hint comes from the server, so only start servers you
  trust.
- After you deny a call, the same call (same tool and arguments, whatever the key order) is
  denied for the rest of the turn without asking again. A different call still asks, and so
  does the next turn. An approval is never remembered: each call that needs one asks.
- If the terminal input ends or fails, every later call that needs approval is denied.
- Tool output is data: it is truncated and wrapped in an `<untrusted-data>` envelope that it
  cannot close. This lowers the risk of prompt injection; it does not remove it.
- Keys are read only from the environment. MCP servers do not inherit them.
- The approval question shows the whole call. If the arguments are longer than 20,000
  characters, the call is denied instead of cut. Ctrl+C at the question ends the turn.
- Control and bidirectional characters in model text are escaped before they reach the
  terminal. Approval questions, tool names and server messages also escape every invisible
  character.
- Known limit on Windows: the MCP SDK checks the protocol version on a short-lived second
  process. If a server is started through a `.cmd` file (such as `npx`) and ignores its stdin
  closing, that process can stay running. The session's own process is ended.

## Test

```bash
npm run check   # eslint, tsc and vitest with coverage
```

The tests need no network and no keys. The coverage gate is 85% of lines.

```bash
npm run test:e2e   # builds, then runs dist/bin.js against LM-Chat's Python MCP server
```

These end-to-end tests script the model over local HTTP in each provider's format, answer
the approval questions and check the saved USD file with usd-core. They use the Python in
`LMCHAT_PYTHON`, else the repository's `.venv`, else `python`. If it lacks `mcp` or
`usd-core`, they are skipped with a message; in CI they fail.

The fixtures in `tests/fixtures/` are written by hand from each API's documented stream
format; they are not captures of live calls. The Anthropic adapter is also tested with real
streams: `tests/providers/anthropic-recorded.test.ts` replays the ones that LM-Chat's
[evaluation](../../evals/README.md) recorded from three Claude models, and compares each turn
that was sent back with what the Python adapter made of it. There are no recordings of OpenAI
or Gemini yet.

## Live edit runs

All the attempts at this edit are listed, with the same prompt: six with a local model on
2026-12-21, six with Claude on 2026-12-22, and one with Gemini on 2026-12-24. Three of those with
Claude had a limit of one tool round, to test what happens when the budget runs out.

### Claude

Windows. All six ran with `--approve-all`, so **nobody was asked to approve anything**: these
runs do not test the approval question. Each one started from a new copy of the example stage.

**Full runs**, 00:50 (Lima), agent at commit `7ab5eb9` and MCP server at `04cf632`. One run per
model, the only attempt of each with the default limit of 8 tool rounds.

```bash
# With ANTHROPIC_API_KEY set.
node dist/bin.js --provider anthropic --model claude-haiku-5-5 --approve-all \
  --max-output-tokens 16000 --mcp-timeout 120 \
  --mcp-env PYTHONPATH=<repo>/exts/orlandodorival.lm_chat \
  --mcp "python -m orlandodorival.lm_chat.mcp_server --stage cell.usda --allow-writes --save-to out.usda" \
  "<the prompt below>"
```

| Model | Time | Requests | Tokens in / out | Exit code | Result |
|---|---|---|---|---|---|
| `claude-haiku-5-5` | 9 s | 4 | 15,511 / 707 | 0 | **Saved correctly** |
| `claude-sonnet-5-6` | 10 s | 4 | 16,448 / 694 | 0 | **Saved correctly** |
| `claude-opus-5-6` | 12 s | 4 | 14,635 / 658 | 0 | **Saved correctly** |

- Every tool call was valid. Each model read the stage first, then sent the cube, its position
  and its material in one `apply_scene_ops` batch, and saved.
- Read with usd-core, the three saved files have the cube with that position and material. The
  input file did not change.
- One run per model shows that the path works, not how often it does.

**Budget runs**, 02:25 (Lima), agent at commit `b909212`, with `--max-tool-rounds 1`. One run per
model, the only attempt of each with this limit. The task needs more than one round, so nothing
was expected to be saved.

| Model | Tool calls | Tokens in / out | Exit code | Result |
|---|---|---|---|---|
| `claude-haiku-5-5` | 1 read | 6,315 / 670 | 3 | Nothing saved, and it said so |
| `claude-sonnet-5-6` | the edit | 6,105 / 474 | 3 | Nothing saved, and it said so |
| `claude-opus-5-6` | 2 reads | 7,560 / 632 | 3 | Nothing saved, and it said so |

- The API accepted the notice of the last request for the three models, and each answer said
  that the tool limit was reached and what was not done.
- Sonnet's edit was applied to the stage in the server's memory only, so it was lost when the
  run ended.

### Gemini

Windows, 2026-12-24, 19:26 (Lima), agent and MCP server at commit `5036c76`, with
`--approve-all`: **nobody was asked to approve anything**. One run, the only attempt, on a new copy
of the example stage.

```bash
# With GEMINI_API_KEY set.
node dist/bin.js --provider gemini --approve-all \
  --max-output-tokens 16000 --mcp-timeout 120 \
  --mcp-env PYTHONPATH=<repo>/exts/orlandodorival.lm_chat \
  --mcp "python -m orlandodorival.lm_chat.mcp_server --stage cell.usda --allow-writes --save-to out.usda" \
  "<the prompt below>"
```

| Model | Time | Requests | Tokens in / out | Exit code | Result |
|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` | 15 s | 3 | 5,604 / 190 | 0 | **Saved correctly** |

- Both tool calls were valid. The model did not read the stage first: it sent the cube, its
  position and its material in one `apply_scene_ops` batch, and saved. The output, without the
  server's first line and with the local path replaced with `<work>`; the agent itself cuts the
  arguments:

```text
[tool] mcp__lm-chat__apply_scene_ops {"ops":[{"path":"/World/Crate","action":"create_prim","prim_type":"Cube"},{"action":"set_transform","path":"/World/Crate","translate":[2,1,0.5]},{"material_path":"/World/Materials/AlertOrange","action…
[tool] mcp__lm-chat__apply_scene_ops → ok (309 chars, 58 ms)
[tool] mcp__lm-chat__save_stage {}
[tool] mcp__lm-chat__save_stage → ok (298 chars, 10 ms)
I have successfully created the cube at `/World/Crate`, moved it to `(2, 1, 0.5)`, bound the material `/World/Materials/AlertOrange` to it, and saved the stage to `<work>/out.usda`.
[completed · 3 round(s) · 5604 in / 190 out tokens]
```

- Read with usd-core, the saved file has the cube with that position and material. The input file
  did not change.
- One run shows that the path works, not how often it does.

### Local model

2026-12-21, Windows, `google/gemma-4-12b-qat` in LM Studio with a 16,384-token context. A and B
failed before the model answered. They used commit `9880be3`, runs 1 to 3 used `a5ed79c`, and
run 4 used `ef026ab`, whose server also offers two more read tools; the edit tool takes the same
arguments. A script answered the approval questions, and each numbered run started from a new
copy of the example stage.

```bash
# OPENAI_BASE_URL is LM Studio's /v1 address; OPENAI_API_KEY is a placeholder it ignores.
node dist/bin.js --provider openai --model google/gemma-4-12b-qat --max-retries 0 \
  --mcp-timeout 120 --mcp-env PYTHONPATH=<repo>/exts/orlandodorival.lm_chat \
  --mcp "python -m orlandodorival.lm_chat.mcp_server --stage cell.usda --allow-writes --save-to out.usda" \
  "Create a Cube prim at /World/Crate, move it to (2, 1, 0.5), bind the material /World/Materials/AlertOrange to it, and then save the stage."
```

| Run | LM Studio | Time | Tokens in / out | Exit code | Result |
|---|---|---|---|---|---|
| A. Approve | not recorded | 77 s | none | 2 | **Not saved: the MCP server did not start in time** |
| B. Approve | not running | 7 s | none | 1 | **Not saved: no connection to the model** |
| 1. Approve | not recorded | 291 s | 34,518 / 1,775 | 0 | **Not saved: test script error** |
| 2. Approve | 0.4.32 | 203 s | unknown | 1 | **Not saved: model error** |
| 3. Deny | 0.4.32 | 214 s | 145,085 / 5,201 | 0 | File unchanged, as expected |
| 4. Approve | 0.4.32 | 66 s | 29,895 / 1,079 | 0 | **Saved correctly** |

- A ran with the default 30 s startup limit on a busy machine. The command above has the longer
  limit that every later attempt used.
- B came just after LM Studio had been turned off.

1. The server rejected the model's first six calls: `bind_material` had fields that do not
   belong to it and no `material_path`. The model then sent one operation per call. The cube
   and its position were applied, but the script had only eight approvals ready and denied the
   last two calls, the material and the save. The answer said so correctly.
2. With every question set to be approved, none came. The model did not finish its first tool
   call within the agent's limit of 8,192 output tokens, and LM Studio could not parse the
   cut-off arguments: `error: unknown: Unexpected end of JSON input`. It was not repeated.
3. The model asked 31 times for the denied edit, although each denial says not to retry, and
   stopped after seven rounds. The answer said that the edit needs approval.
4. The server again rejected the first six calls, for the same extra fields in
   `bind_material`. The model then sent valid ones and saved; nine questions were approved.
   Read with usd-core, the saved file has the cube with that position and material, and
   everything else authored in the stage is equal to the original.

The input file always kept the same bytes, and only run 4 wrote an output file. Since run 3, the
agent no longer asks again about a call that was just denied, and it says what an error like
that of run 2 can mean. The console output of every attempt was kept, but outside this
repository, because it contains local paths.

## Differences from the Python core

- Python asks for approval for every MCP tool; this agent trusts `readOnlyHint: true`.
- When a budget runs out, the last request of this agent keeps the tool definitions and forbids
  calls, with every provider. Python does that only with Claude, whose signed thinking needs it
  (`tool_choice: none`), and sends the others no tools.
- Claude gets the notice of that request in a system message from this agent, and in a text
  block after the tool results from Python. Neither puts it inside a tool result.
