// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * `lmchat-agent`: run one agent turn from the terminal.
 *
 *   lmchat-agent --provider openai|anthropic|gemini [--model ID] [--mcp "<command>"]...
 *                [--mcp-env NAME=text]... [--mcp-timeout SECONDS]
 *                [--max-output-tokens N] [--approve-all] [--json] "prompt"
 *
 * Model text streams to stdout; tool activity and the summary go to stderr. With
 * `--json`, every agent event is written to stdout as one JSON line instead.
 * API keys are read only from the environment.
 *
 * Exit codes: 0 the turn finished (including a refusal), 1 provider error, 2 usage or
 * setup error, 3 a budget ran out (the partial answer is still printed), 130 aborted.
 */
import { parseArgs } from 'node:util';
import { createApprovalPolicy, terminalAsk, type Ask } from './approval.ts';
import { DEFAULT_BUDGETS, runAgent, type AgentBudgets, type AgentEvent, type ToolExecutor } from './loop.ts';
import {
  DEFAULT_STARTUP_TIMEOUT_MS,
  McpToolbox,
  splitCommandLine,
  type McpConnectOptions,
  type McpServerSpec,
  type SkippedTool,
} from './mcp.ts';
import {
  API_KEY_ENV,
  DEFAULT_MODELS,
  PROVIDER_NAMES,
  apiKeyFromEnv,
  createProvider as defaultCreateProvider,
  isProviderName,
} from './providers/index.ts';
import { revealHidden, safeForTerminal, sliceText } from './terminal.ts';
import { CLOUD_MAX_OUTPUT_TOKENS, LOCAL_MAX_OUTPUT_TOKENS } from './types.ts';
import type { AssistantMessage, Message, StopReason } from './types.ts';

export const VERSION = '0.1.0';

export const HELP = `Usage: lmchat-agent --provider <name> [options] "prompt"

Runs one agent turn: the model streams its answer and calls tools served by MCP servers.

Options:
  -p, --provider <name>     openai | anthropic | gemini (required)
  -m, --model <id>          model id (defaults: ${PROVIDER_NAMES.map((name) => `${name} ${DEFAULT_MODELS[name]}`).join(', ')})
      --mcp <command>       start an MCP server over stdio, e.g. --mcp "node server.js"; repeatable
      --mcp-env <NAME=text> set a variable for the MCP servers (they do not inherit yours); repeatable
      --mcp-timeout <s>     seconds per startup request of an MCP server, default ${String(DEFAULT_STARTUP_TIMEOUT_MS / 1000)}
      --approve-all         run tools that are not read-only without asking
      --json                write every event to stdout as one JSON line
      --system <text>       replace the default system prompt
      --max-tool-rounds <n> default ${String(DEFAULT_BUDGETS.maxToolRounds)}
      --max-output-tokens <n>
                            per request, reasoning included; default ${String(CLOUD_MAX_OUTPUT_TOKENS)},
                            or ${String(LOCAL_MAX_OUTPUT_TOKENS)} on a server set with OPENAI_BASE_URL or ANTHROPIC_BASE_URL
      --max-repairs <n>     default ${String(DEFAULT_BUDGETS.maxRepairs)}
      --tool-timeout <s>    seconds per tool call, default ${String(DEFAULT_BUDGETS.toolTimeoutMs / 1000)}
      --max-retries <n>     SDK retries on 429/5xx, default 2
  -h, --help                show this help
  -v, --version             show the version

Keys come only from the environment: ${PROVIDER_NAMES.map((name) => API_KEY_ENV[name].join(' or ')).join(', ')}.
Tools not declared read-only (readOnlyHint) need approval: asked on an interactive
terminal, denied otherwise unless --approve-all is given.
The prompt can also be piped on stdin.

Exit codes: 0 finished, 1 provider error, 2 usage or setup error,
3 a tool or repair budget ran out, 130 aborted.
`;

export interface Writable {
  write(chunk: string): unknown;
}

export interface Toolbox extends ToolExecutor {
  readonly skipped?: readonly SkippedTool[];
  close(): Promise<void>;
}

export type McpStartOptions = Required<Pick<McpConnectOptions, 'signal' | 'startupTimeoutMs'>>;

export interface CliIO {
  readonly argv: readonly string[];
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly stdin: NodeJS.ReadableStream & { readonly isTTY?: boolean };
  readonly stdout: Writable;
  readonly stderr: Writable & NodeJS.WritableStream;
  readonly signal?: AbortSignal;
  /** Test seams; the defaults are the real implementations. */
  readonly createProvider?: typeof defaultCreateProvider;
  readonly connectMcp?: (
    specs: readonly McpServerSpec[],
    options: McpStartOptions,
  ) => Promise<Toolbox>;
  /** `null` means no terminal to ask on. */
  readonly ask?: Ask | null;
}

class UsageError extends Error {}

/** Allowed values of the numeric flags. The upper bounds are sanity limits. */
const LIMITS = {
  'max-tool-rounds': [1, 1000],
  'max-output-tokens': [1, 1_000_000],
  'max-repairs': [0, 1000],
  'tool-timeout': [1, 86_400],
  'max-retries': [0, 20],
  'mcp-timeout': [1, 3600],
} as const;

/** `NAME=text`. The text is left out of the error, because it may be a secret. */
function parseVariable(assignment: string): [string, string] {
  const match = /^([^=\s]+)=(.*)$/s.exec(assignment);
  if (match?.[1] === undefined || match[2] === undefined) throw new UsageError('--mcp-env must be NAME=text');
  return [match[1], match[2]];
}

function integerFlag(flag: keyof typeof LIMITS, value: string | undefined, fallback: number): number {
  if (value === undefined) return fallback;
  const [min, max] = LIMITS[flag];
  const number = /^\d+$/.test(value) ? Number(value) : NaN;
  if (!(number >= min && number <= max)) {
    throw new UsageError(`--${flag} must be a whole number from ${String(min)} to ${String(max)}, got '${value}'`);
  }
  return number;
}

/** One line of text that a server or a model sent, safe to print. */
function oneLine(text: string): string {
  return revealHidden(text.replace(/\s+/g, ' ').trim());
}

function errorText(error: unknown): string {
  return oneLine(error instanceof Error ? error.message : String(error));
}

async function readAll(stream: NodeJS.ReadableStream): Promise<string> {
  let text = '';
  for await (const chunk of stream) text += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
  return text;
}

function finalText(messages: readonly Message[]): string {
  const assistants = messages.filter((message): message is AssistantMessage => message.role === 'assistant');
  return assistants.at(-1)?.content ?? '';
}

function preview(text: string, max = 200): string {
  const flat = text.replace(/\s+/g, ' ').trim();
  return oneLine(flat.length > max ? `${sliceText(flat, max)}…` : flat);
}

/** Why the answer may be incomplete, for stops other than a normal end. */
const STOP_WARNINGS: Partial<Record<StopReason, string>> = {
  max_tokens: 'the answer was cut off at the output token limit (max_tokens); reasoning counts toward it, and --max-output-tokens changes it',
  refusal: 'the model declined this request',
  content_filter: "the provider's safety filter stopped the answer (content_filter)",
  other: 'the provider stopped the answer early (other)',
};

const EXHAUSTED_TEXT = {
  tool_budget_exhausted: 'tool budget reached',
  repair_budget_exhausted: 'too many rounds with invalid tool calls',
} as const;

/** Converts an agent event to its JSONL form (the turn's messages are left out). */
export function toJsonLine(event: AgentEvent): string {
  if (event.type === 'turn_end') {
    const { messages, ...rest } = event;
    return JSON.stringify({ ...rest, text: finalText(messages) });
  }
  return JSON.stringify(event);
}

interface RenderState {
  textOpen: boolean;
  /** A carriage return at the end of a delta: the line feed may come in the next one. */
  heldReturn: string;
}

function closeText(stdout: Writable, state: RenderState): void {
  if (!state.textOpen) return;
  stdout.write(`${safeForTerminal(state.heldReturn)}\n`);
  state.textOpen = false;
  state.heldReturn = '';
}

function renderHuman(event: AgentEvent, stdout: Writable, stderr: Writable, state: RenderState): void {
  switch (event.type) {
    case 'text_delta': {
      const text = state.heldReturn + event.text;
      state.heldReturn = text.endsWith('\r') ? '\r' : '';
      stdout.write(safeForTerminal(text.slice(0, text.length - state.heldReturn.length)));
      state.textOpen = true;
      break;
    }
    case 'round_start':
      if (event.exhausted !== undefined) {
        stderr.write(`[${EXHAUSTED_TEXT[event.exhausted]}: asking for a final answer without tools]\n`);
      }
      break;
    case 'tool_call':
      closeText(stdout, state);
      stderr.write(`[tool] ${oneLine(event.name)} ${preview(event.argumentsJson)}\n`);
      break;
    case 'tool_result': {
      const detail = event.outcome === 'ok' ? `${String(event.content.length)} chars` : preview(event.content, 160);
      stderr.write(`[tool] ${oneLine(event.name)} → ${event.outcome} (${detail}, ${String(event.durationMs)} ms)\n`);
      break;
    }
    case 'turn_end': {
      closeText(stdout, state);
      // A provider that sent no final count reported at least these tokens.
      const least = event.usage.partial === true ? 'at least ' : '';
      const tokens = `${least}${String(event.usage.inputTokens)} in / ${String(event.usage.outputTokens)} out tokens`;
      if (event.error !== undefined) {
        const status = event.error.status === undefined ? '' : ` ${String(event.error.status)}`;
        stderr.write(`error: ${event.error.kind}${status}: ${oneLine(event.error.message)}\n`);
      }
      const warning = event.stopDetail ?? (event.stopReason === undefined ? undefined : STOP_WARNINGS[event.stopReason]);
      if (warning !== undefined) stderr.write(`warning: ${oneLine(warning)}\n`);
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
  if (event.reason === 'tool_budget_exhausted' || event.reason === 'repair_budget_exhausted') return 3;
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
  let maxOutputTokens: number | undefined;
  let startupTimeoutMs: number;
  let servers: McpServerSpec[];
  try {
    const provider = values.provider;
    if (provider === undefined) throw new UsageError('--provider is required');
    if (!isProviderName(provider)) throw new UsageError(`unknown provider '${provider}' (use ${PROVIDER_NAMES.join(', ')})`);
    budgets = {
      ...DEFAULT_BUDGETS,
      maxToolRounds: integerFlag('max-tool-rounds', values['max-tool-rounds'], DEFAULT_BUDGETS.maxToolRounds),
      maxRepairs: integerFlag('max-repairs', values['max-repairs'], DEFAULT_BUDGETS.maxRepairs),
      toolTimeoutMs: integerFlag('tool-timeout', values['tool-timeout'], DEFAULT_BUDGETS.toolTimeoutMs / 1000) * 1000,
    };
    const outputFlag = values['max-output-tokens'];
    if (outputFlag !== undefined) maxOutputTokens = integerFlag('max-output-tokens', outputFlag, 0);
    maxRetries = integerFlag('max-retries', values['max-retries'], 2);
    startupTimeoutMs = integerFlag('mcp-timeout', values['mcp-timeout'], DEFAULT_STARTUP_TIMEOUT_MS / 1000) * 1000;
    const env = Object.fromEntries((values['mcp-env'] ?? []).map(parseVariable));
    servers = (values.mcp ?? []).map((line) => {
      const [command, ...args] = splitCommandLine(line);
      if (command === undefined) throw new UsageError('--mcp needs a command');
      return { command, args, env };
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

  // Aborted by the caller's signal or by Ctrl+C at the approval question.
  const controller = new AbortController();
  const signal = io.signal === undefined ? controller.signal : AbortSignal.any([io.signal, controller.signal]);

  // Before the servers start, so an input error in the meantime is handled too.
  const ask =
    io.ask === undefined
      ? terminalAsk(io.stdin, io.stderr, () => {
          controller.abort();
        })
      : (io.ask ?? undefined);

  let toolbox: Toolbox | undefined;
  if (servers.length > 0) {
    const connect =
      io.connectMcp ??
      ((specs: readonly McpServerSpec[], options: McpStartOptions) => McpToolbox.connectStdio(specs, options));
    try {
      toolbox = await connect(servers, { signal, startupTimeoutMs });
    } catch (error) {
      if (signal.aborted) {
        io.stderr.write('[aborted while starting the MCP server]\n');
        return 130;
      }
      io.stderr.write(`error: could not start the MCP server: ${errorText(error)}\n`);
      return 2;
    }
    for (const skipped of toolbox.skipped ?? []) {
      io.stderr.write(
        `warning: skipped tool '${oneLine(skipped.tool)}' of '${oneLine(skipped.server)}': ${oneLine(skipped.reason)}\n`,
      );
    }
  }

  const approver = createApprovalPolicy({ approveAll: values['approve-all'] === true, ...(ask === undefined ? {} : { ask }) });
  const json = values.json === true;
  const state: RenderState = { textOpen: false, heldReturn: '' };
  let code = 1;
  try {
    for await (const event of runAgent({
      provider,
      ...(toolbox === undefined ? {} : { executor: toolbox }),
      approver,
      prompt,
      budgets,
      ...(maxOutputTokens === undefined ? {} : { maxOutputTokens }),
      ...(values.system === undefined ? {} : { system: values.system }),
      signal,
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
      'mcp-env': { type: 'string', multiple: true },
      'mcp-timeout': { type: 'string' },
      'approve-all': { type: 'boolean' },
      json: { type: 'boolean' },
      system: { type: 'string' },
      'max-tool-rounds': { type: 'string' },
      'max-output-tokens': { type: 'string' },
      'max-repairs': { type: 'string' },
      'tool-timeout': { type: 'string' },
      'max-retries': { type: 'string' },
      help: { type: 'boolean', short: 'h' },
      version: { type: 'boolean', short: 'v' },
    },
  });
}
