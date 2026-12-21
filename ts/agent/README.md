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
- **Deterministic tests.** Provider streams are replayed from fixtures through an injected
  `fetch`; the MCP server in the tests is real.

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
finished, 1 provider error, 2 usage or setup error, 130 aborted.

## Architecture

```text
cli.ts ── loop.ts ──┬── providers/ (openai, anthropic, gemini) ── official SDK ── fetch
                    ├── approval.ts
                    └── mcp.ts ── MCP server (stdio)
```

- `types.ts`: messages, stream events and the `ChatProvider` interface. A provider never
  throws; a failed request ends its stream with an `error` event.
- `providers/`: build each request and translate each stream. A turn's native items are kept
  and sent back unchanged.
- `loop.ts`: the turn. Defaults: 8 tool rounds, 2 repair rounds, 8 calls per round, 120 s
  per call and 60,000 characters per result. When a budget runs out, it makes one last
  request with tool calls disabled, so there is still an answer.
- `mcp.ts`: starts the servers, names tools `mcp__<server>__<tool>` and calls them.
- `schema.ts`: maps an MCP input schema to each provider's tool format.

## Safety

- A tool runs without asking only if its server declares `readOnlyHint: true`. Any other
  tool, including one with no hint, asks on an interactive terminal and is denied elsewhere,
  unless `--approve-all` is given. The hint comes from the server, so only start servers you
  trust.
- Tool output is data: it is truncated and wrapped in an `<untrusted-data>` envelope that it
  cannot close. This lowers the risk of prompt injection; it does not remove it.
- Keys are read only from the environment. MCP servers do not inherit them.
- Control characters in model and tool text are escaped before they reach the terminal.

## Test

```bash
npm run check   # eslint, tsc and vitest with coverage
```

The tests need no network and no keys. The coverage gate is 85% of lines.

The fixtures in `tests/fixtures/` are written by hand from each API's documented stream
format; they are not captures of live calls.

## Differences from the Python core

- Python asks for approval for every MCP tool; this agent trusts `readOnlyHint: true`.
- Python's last request sends no tools. This one keeps the definitions and forbids calls, so
  the conversation that produced signed thinking blocks does not change.
