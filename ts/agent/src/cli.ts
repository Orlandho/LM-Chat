// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * `lmchat-agent`: run one agent turn from the terminal.
 *
 *   lmchat-agent --provider openai|anthropic|gemini [--model ID] [--mcp "<command>"]...
 *                [--approve-all] [--json] "prompt"
 *
 * Model text streams to stdout; tool activity and the summary go to stderr. With
 * `--json`, every agent event is written to stdout as one JSON line instead.
 * API keys are read only from the environment.
 *
 * Exit codes: 0 the turn finished (including a budget stop or a refusal), 1 provider
 * error, 2 usage or setup error, 130 aborted.
 */
import { parseArgs } from 'node:util';
import { createApprovalPolicy, terminalAsk, type Ask } from './approval.ts';
import { DEFAULT_BUDGETS, runAgent, type AgentBudgets, type AgentEvent, type ToolExecutor } from './loop.ts';
import { McpToolbox, splitCommandLine, type McpServerSpec, type SkippedTool } from './mcp.ts';
import {
  API_KEY_ENV,
  DEFAULT_MODELS,
  PROVIDER_NAMES,
  apiKeyFromEnv,
  createProvider as defaultCreateProvider,
  isProviderName,
} from './providers/index.ts';
import { safeForTerminal } from './terminal.ts';
import type { AssistantMessage, Message } from './types.ts';

export const VERSION = '0.1.0';

export const HELP = `Usage: lmchat-agent --provider <name> [options] "prompt"

Runs one agent turn: the model streams its answer and calls tools served by MCP servers.

Options:
  -p, --provider <name>     openai | anthropic | gemini (required)
  -m, --model <id>          model id (defaults: ${PROVIDER_NAMES.map((name) => `${name} ${DEFAULT_MODELS[name]}`).join(', ')})
      --mcp <command>       start an MCP server over stdio, e.g. --mcp "node server.js"; repeatable
      --approve-all         run tools that are not read-only without asking
      --json                write every event to stdout as one JSON line
      --system <text>       replace the default system prompt
      --max-tool-rounds <n> default ${String(DEFAULT_BUDGETS.maxToolRounds)}
      --max-repairs <n>     default ${String(DEFAULT_BUDGETS.maxRepairs)}
      --tool-timeout <s>    seconds per tool call, default ${String(DEFAULT_BUDGETS.toolTimeoutMs / 1000)}
      --max-retries <n>     SDK retries on 429/5xx, default 2
  -h, --help                show this help
  -v, --version             show the version

Keys come only from the environment: ${PROVIDER_NAMES.map((name) => API_KEY_ENV[name].join(' or ')).join(', ')}.
Tools not declared read-only (readOnlyHint) need approval: asked on an interactive
terminal, denied otherwise unless --approve-all is given.
The prompt can also be piped on stdin.
`;

export interface Writable {
  write(chunk: string): unknown;
}

export interface Toolbox extends ToolExecutor {
  readonly skipped?: readonly SkippedTool[];
  close(): Promise<void>;
}

export interface CliIO {
  readonly argv: readonly string[];
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly stdin: NodeJS.ReadableStream & { readonly isTTY?: boolean };
  readonly stdout: Writable;
  readonly stderr: Writable & NodeJS.WritableStream;
  readonly signal?: AbortSignal;
  /** Test seams; the defaults are the real implementations. */
  readonly createProvider?: typeof defaultCreateProvider;
  readonly connectMcp?: (specs: readonly McpServerSpec[]) => Promise<Toolbox>;
  /** `null` means no terminal to ask on. */
  readonly ask?: Ask | null;
}

class UsageError extends Error {}

function positiveInteger(value: string | undefined, flag: string, fallback: number): number {
  if (value === undefined) return fallback;
  const number = Number(value);
  if (!Number.isInteger(number) || number < 0) throw new UsageError(`${flag} must be a whole number, got '${value}'`);
  return number;
}

async function readAll(stream: NodeJS.ReadableStream): Promise<string> {
  let text = '';
  for await (const chunk of stream) text += typeof chunk === 'string' ? chunk : (chunk as Buffer).toString('utf8');
  return text;
}

function finalText(messages: readonly Message[]): string {
  const assistants = messages.filter((message): message is AssistantMessage => message.role === 'assistant');
  return assistants.at(-1)?.content ?? '';
}

function preview(text: string, max = 200): string {
  const flat = text.replace(/\s+/g, ' ').trim();
  return safeForTerminal(flat.length > max ? `${flat.slice(0, max)}…` : flat);
}

/** Converts an agent event to its JSONL form (the turn's messages are left out). */
export function toJsonLine(event: AgentEvent): string {
  if (event.type === 'turn_end') {
    const { messages, ...rest } = event;
    return JSON.stringify({ ...rest, text: finalText(messages) });
  }
  return JSON.stringify(event);
}

function renderHuman(event: AgentEvent, stdout: Writable, stderr: Writable, state: { textOpen: boolean }): void {
  switch (event.type) {
    case 'text_delta':
      stdout.write(safeForTerminal(event.text));
      state.textOpen = true;
      break;
    case 'round_start':
      if (event.finalSynthesis) stderr.write('[tool budget reached: asking for a final answer without tools]\n');
      break;
    case 'tool_call':
      if (state.textOpen) {
        stdout.write('\n');
        state.textOpen = false;
      }
      stderr.write(`[tool] ${safeForTerminal(event.name)} ${preview(event.argumentsJson)}\n`);
      break;
    case 'tool_result': {
      const detail = event.outcome === 'ok' ? `${String(event.content.length)} chars` : preview(event.content, 160);
      stderr.write(`[tool] ${safeForTerminal(event.name)} → ${event.outcome} (${detail}, ${String(event.durationMs)} ms)\n`);
      break;
    }
    case 'turn_end': {
      if (state.textOpen) stdout.write('\n');
      const tokens = `${String(event.usage.inputTokens)} in / ${String(event.usage.outputTokens)} out tokens`;
      if (event.error !== undefined) {
        const status = event.error.status === undefined ? '' : ` ${String(event.error.status)}`;
        stderr.write(`error: ${event.error.kind}${status}: ${safeForTerminal(event.error.message)}\n`);
      }
      stderr.write(`[${event.reason} · ${String(event.rounds)} round(s) · ${tokens}]\n`);
      break;
    }
    default:
      break;
  }
}

function exitCode(event: Extract<AgentEvent, { type: 'turn_end' }>): number {
  if (event.reason === 'aborted') return 130;
  if (event.reason === 'provider_error') return 1;
  return 0;
}

export async function main(io: CliIO): Promise<number> {
  let parsed: ReturnType<typeof parseCli>;
  try {
    parsed = parseCli(io.argv);
  } catch (error) {
    io.stderr.write(`error: ${error instanceof Error ? error.message : String(error)}\n\n${HELP}`);
    return 2;
  }
  const { values, positionals } = parsed;
  if (values.help === true) {
    io.stdout.write(HELP);
    return 0;
  }
  if (values.version === true) {
    io.stdout.write(`${VERSION}\n`);
    return 0;
  }

  let budgets: AgentBudgets;
  let maxRetries: number;
  let servers: McpServerSpec[];
  try {
    const provider = values.provider;
    if (provider === undefined) throw new UsageError('--provider is required');
    if (!isProviderName(provider)) throw new UsageError(`unknown provider '${provider}' (use ${PROVIDER_NAMES.join(', ')})`);
    budgets = {
      ...DEFAULT_BUDGETS,
      maxToolRounds: positiveInteger(values['max-tool-rounds'], '--max-tool-rounds', DEFAULT_BUDGETS.maxToolRounds),
      maxRepairs: positiveInteger(values['max-repairs'], '--max-repairs', DEFAULT_BUDGETS.maxRepairs),
      toolTimeoutMs:
        positiveInteger(values['tool-timeout'], '--tool-timeout', DEFAULT_BUDGETS.toolTimeoutMs / 1000) * 1000,
    };
    maxRetries = positiveInteger(values['max-retries'], '--max-retries', 2);
    servers = (values.mcp ?? []).map((line) => {
      const [command, ...args] = splitCommandLine(line);
      if (command === undefined) throw new UsageError('--mcp needs a command');
      return { command, args };
    });
  } catch (error) {
    io.stderr.write(`error: ${error instanceof Error ? error.message : String(error)}\n`);
    return 2;
  }
  const providerName = values.provider as Parameters<typeof apiKeyFromEnv>[0];

  let prompt = positionals.join(' ').trim();
  if (prompt === '' && io.stdin.isTTY !== true) prompt = (await readAll(io.stdin)).trim();
  if (prompt === '') {
    io.stderr.write(`error: no prompt given\n\n${HELP}`);
    return 2;
  }

  const apiKey = apiKeyFromEnv(providerName, io.env);
  if (apiKey === undefined) {
    io.stderr.write(
      `error: no API key for ${providerName}. Set ${API_KEY_ENV[providerName].join(' or ')} in the environment ` +
        '(keys are never read from flags or files).\n',
    );
    return 2;
  }

  const createProvider = io.createProvider ?? defaultCreateProvider;
  const provider = createProvider(providerName, {
    apiKey,
    maxRetries,
    ...(values.model === undefined ? {} : { model: values.model }),
  });

  let toolbox: Toolbox | undefined;
  if (servers.length > 0) {
    const connect = io.connectMcp ?? ((specs: readonly McpServerSpec[]) => McpToolbox.connectStdio(specs));
    try {
      toolbox = await connect(servers);
    } catch (error) {
      io.stderr.write(`error: could not start the MCP server: ${error instanceof Error ? error.message : String(error)}\n`);
      return 2;
    }
    for (const skipped of toolbox.skipped ?? []) {
      io.stderr.write(`warning: skipped tool '${skipped.tool}' of '${skipped.server}': ${skipped.reason}\n`);
    }
  }

  const ask = io.ask === undefined ? terminalAsk(io.stdin, io.stderr) : (io.ask ?? undefined);
  const approver = createApprovalPolicy({ approveAll: values['approve-all'] === true, ...(ask === undefined ? {} : { ask }) });
  const json = values.json === true;
  const state = { textOpen: false };
  let code = 1;
  try {
    for await (const event of runAgent({
      provider,
      ...(toolbox === undefined ? {} : { executor: toolbox }),
      approver,
      prompt,
      budgets,
      ...(values.system === undefined ? {} : { system: values.system }),
      ...(io.signal === undefined ? {} : { signal: io.signal }),
    })) {
      if (json) io.stdout.write(`${toJsonLine(event)}\n`);
      else renderHuman(event, io.stdout, io.stderr, state);
      if (event.type === 'turn_end') code = exitCode(event);
    }
  } finally {
    await toolbox?.close();
  }
  return code;
}

function parseCli(argv: readonly string[]) {
  return parseArgs({
    args: [...argv],
    allowPositionals: true,
    strict: true,
    options: {
      provider: { type: 'string', short: 'p' },
      model: { type: 'string', short: 'm' },
      mcp: { type: 'string', multiple: true },
      'approve-all': { type: 'boolean' },
      json: { type: 'boolean' },
      system: { type: 'string' },
      'max-tool-rounds': { type: 'string' },
      'max-repairs': { type: 'string' },
      'tool-timeout': { type: 'string' },
      'max-retries': { type: 'string' },
      help: { type: 'boolean', short: 'h' },
      version: { type: 'boolean', short: 'v' },
    },
  });
}
