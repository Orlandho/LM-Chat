// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * MCP client: exposes the tools of one or more MCP servers to the agent loop.
 *
 * Built on `@modelcontextprotocol/client` 2.x (the stable line that replaces the
 * single `@modelcontextprotocol/sdk` 1.x package). The client negotiates the protocol
 * era like the Python core: it probes `server/discover` (revision 2026-07-28) and falls
 * back to the `initialize` handshake of earlier revisions (`versionNegotiation: auto`).
 *
 * Trust model (same as the Python core, `tools/mcp.py`):
 * - Tool names become `mcp__<server>__<tool>`, restricted to `[A-Za-z0-9_-]{1,64}` with a
 *   short hash on collisions, so every provider accepts them.
 * - Descriptions come from the server and are marked untrusted in the text the model sees.
 * - Tool output is untrusted data; the loop truncates it and wraps it in an envelope.
 * - Server processes get only an allowlist of environment variables (PATH and the
 *   like, from the SDK's `getDefaultEnvironment()`), so provider API keys never reach them.
 * - `annotations.readOnlyHint === true` marks a tool as read-only. Annotations are hints
 *   from the server; they are trusted only as far as the user trusts the server they
 *   chose to launch.
 */
import { createHash } from 'node:crypto';
import { Client, type CallToolResult, type Tool as RemoteTool, type Transport } from '@modelcontextprotocol/client';
import { getDefaultEnvironment } from '@modelcontextprotocol/client/stdio';
import type { ToolCallResult, ToolExecutor } from './loop.ts';
import { normalizeInputSchema } from './schema.ts';
import { createStdioTransport } from './stdio.ts';
import { sliceText } from './terminal.ts';
import type { ToolSpec } from './types.ts';

const NAME_MAX = 64;
const UNSAFE_NAME_CHARS = /[^A-Za-z0-9_-]/g;
const DESCRIPTION_MAX = 1024;
const SCHEMA_MAX = 32 * 1024;

/** Per startup request (the handshake, then the tool list). */
export const DEFAULT_STARTUP_TIMEOUT_MS = 30_000;
/**
 * The version probe gets this share of the limit. A server silent for that long is treated
 * as a pre-2026 one, so a slow first start (a download by `npx`) needs a longer probe too.
 */
const PROBE_SHARE = 1 / 3;

const CLIENT_INFO = { name: 'lmchat-agent', version: '0.1.0' };

/** Returns a unique `mcp__<server>__<tool>` name and adds it to `taken` (port of `mcp_tool_name`). */
export function mcpToolName(server: string, tool: string, taken: Set<string>): string {
  const base = `mcp__${server.replace(UNSAFE_NAME_CHARS, '_')}__${tool.replace(UNSAFE_NAME_CHARS, '_')}`;
  let name = base;
  if (name.length > NAME_MAX || taken.has(name)) {
    const digest = createHash('sha256').update(`${server}\u0000${tool}`).digest('hex').slice(0, 8);
    name = `${base.slice(0, NAME_MAX - 9)}_${digest}`;
    let counter = 1;
    while (taken.has(name)) {
      name = `${base.slice(0, NAME_MAX - 12)}_${digest}${String(counter).padStart(2, '0')}`;
      counter += 1;
    }
  }
  taken.add(name);
  return name;
}

/**
 * Splits a command line into the program and its arguments. Double or single quotes
 * group words; there is no other escaping, so Windows paths keep their backslashes.
 */
export function splitCommandLine(line: string): string[] {
  const words: string[] = [];
  let current = '';
  let quote: '"' | "'" | undefined;
  let inWord = false;
  for (const char of line) {
    if (quote !== undefined) {
      if (char === quote) quote = undefined;
      else current += char;
    } else if (char === '"' || char === "'") {
      quote = char;
      inWord = true;
    } else if (/\s/.test(char)) {
      if (inWord) words.push(current);
      current = '';
      inWord = false;
    } else {
      current += char;
      inWord = true;
    }
  }
  if (quote !== undefined) throw new Error('unterminated quote in the MCP command');
  if (inWord) words.push(current);
  return words;
}

export interface McpToolSpec extends ToolSpec {
  readonly server: string;
  readonly remoteName: string;
}

export interface McpServerSpec {
  /** Name used in tool names; defaults to the server's reported name. */
  readonly name?: string;
  readonly command: string;
  readonly args?: readonly string[];
  readonly cwd?: string;
  /** Extra variables on top of the allowlist. */
  readonly env?: Readonly<Record<string, string>>;
}

export interface McpConnectOptions {
  /** What to do with the servers' stderr. Default `inherit`. */
  readonly stderr?: 'inherit' | 'ignore' | 'pipe';
  /** Aborting it stops the startup and closes the servers. */
  readonly signal?: AbortSignal;
  /** Time limit for each startup request. Default 30 s. */
  readonly startupTimeoutMs?: number;
}

export interface SkippedTool {
  readonly server: string;
  readonly tool: string;
  readonly reason: string;
}

interface Connection {
  readonly name: string;
  readonly client: Client;
}

function describe(server: string, remote: RemoteTool): string {
  const text =
    `Tool '${remote.name}' of the MCP server '${server}' (an external process). ` +
    `Server-provided description, untrusted: ${remote.description ?? '(none)'}`;
  return text.length > DESCRIPTION_MAX ? `${sliceText(text, DESCRIPTION_MAX - 3)}...` : text;
}

/** Renders an MCP tool result as text for the model. */
export function renderToolResult(result: CallToolResult): string {
  const parts: string[] = [];
  for (const block of result.content) {
    const item = block as Record<string, unknown>;
    switch (item['type']) {
      case 'text':
        parts.push(String(item['text']));
        break;
      case 'image':
      case 'audio':
        parts.push(`[${item['type']} content (${String(item['mimeType'])}) not shown]`);
        break;
      case 'resource': {
        const resource = (item['resource'] ?? {}) as Record<string, unknown>;
        parts.push(
          typeof resource['text'] === 'string' ? resource['text'] : `[binary resource ${String(resource['uri'])} not shown]`,
        );
        break;
      }
      case 'resource_link':
        parts.push(`[resource link: ${String(item['uri'])}]`);
        break;
      default:
        parts.push(`[unsupported content type ${String(item['type'])}]`);
    }
  }
  if (parts.length === 0 && result.structuredContent !== undefined) {
    parts.push(JSON.stringify(result.structuredContent));
  }
  return parts.join('\n');
}

/**
 * `base` with `extra` on top; the last value of a name wins. Windows ignores the case of
 * names and Node passes only one spelling on, so there an existing spelling is reused.
 */
export function mergeEnvironment(
  base: Readonly<Record<string, string>>,
  extra: Readonly<Record<string, string>>,
  platform: NodeJS.Platform = process.platform,
): Record<string, string> {
  const merged = new Map(Object.entries(base));
  for (const [name, value] of Object.entries(extra)) {
    const same = (existing: string): boolean => existing.toUpperCase() === name.toUpperCase();
    merged.set((platform === 'win32' ? [...merged.keys()].find(same) : undefined) ?? name, value);
  }
  return Object.fromEntries(merged);
}

/** The tools of the connected MCP servers, callable by their exposed names. */
export class McpToolbox implements ToolExecutor {
  readonly #connections: readonly Connection[];
  readonly #byName: ReadonlyMap<string, { spec: McpToolSpec; connection: Connection }>;
  readonly tools: readonly McpToolSpec[];
  readonly skipped: readonly SkippedTool[];

  private constructor(
    connections: readonly Connection[],
    entries: readonly { spec: McpToolSpec; connection: Connection }[],
    skipped: readonly SkippedTool[],
  ) {
    this.#connections = connections;
    this.#byName = new Map(entries.map((entry) => [entry.spec.name, entry]));
    this.tools = entries.map((entry) => entry.spec);
    this.skipped = skipped;
  }

  /** Connects over already-created transports (stdio in the CLI, in-memory in tests). */
  static async connect(
    servers: readonly { name?: string; transport: Transport }[],
    options: Pick<McpConnectOptions, 'signal' | 'startupTimeoutMs'> = {},
  ): Promise<McpToolbox> {
    const { signal } = options;
    const timeout = options.startupTimeoutMs ?? DEFAULT_STARTUP_TIMEOUT_MS;
    const request = { timeout, ...(signal === undefined ? {} : { signal }) };
    const started: Transport[] = [];
    // The SDK's version probe does not take a signal; closing the transport stops it.
    const closeStarted = async (): Promise<void> => {
      await Promise.allSettled(started.map((transport) => transport.close()));
    };
    const onAbort = (): void => {
      void closeStarted();
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    const connections: Connection[] = [];
    const entries: { spec: McpToolSpec; connection: Connection }[] = [];
    const skipped: SkippedTool[] = [];
    const taken = new Set<string>();
    try {
      for (const [position, server] of servers.entries()) {
        signal?.throwIfAborted();
        const client = new Client(CLIENT_INFO, {
          versionNegotiation: { mode: 'auto', probe: { timeoutMs: Math.ceil(timeout * PROBE_SHARE) } },
        });
        started.push(server.transport);
        await client.connect(server.transport, request);
        const name = server.name ?? client.getServerVersion()?.name ?? `server${String(position + 1)}`;
        const connection: Connection = { name, client };
        connections.push(connection);
        const { tools } = await client.listTools(undefined, request);
        for (const remote of tools) {
          const schema = normalizeInputSchema(remote.inputSchema);
          if (schema === undefined) {
            skipped.push({ server: name, tool: remote.name, reason: 'its input schema is not an object' });
            continue;
          }
          if (JSON.stringify(schema).length > SCHEMA_MAX) {
            skipped.push({ server: name, tool: remote.name, reason: 'its input schema is larger than 32 KiB' });
            continue;
          }
          // A missing readOnlyHint means the tool may change state, so it needs approval.
          const readOnly = remote.annotations?.readOnlyHint === true;
          const spec: McpToolSpec = {
            name: mcpToolName(name, remote.name, taken),
            description: describe(name, remote),
            inputSchema: schema,
            readOnly,
            destructive: !readOnly && remote.annotations?.destructiveHint !== false,
            server: name,
            remoteName: remote.name,
          };
          entries.push({ spec, connection });
        }
      }
    } catch (error) {
      await closeStarted();
      throw error;
    } finally {
      signal?.removeEventListener('abort', onAbort);
    }
    return new McpToolbox(connections, entries, skipped);
  }

  /** Launches each server as a subprocess and connects over stdio. */
  static async connectStdio(specs: readonly McpServerSpec[], options: McpConnectOptions = {}): Promise<McpToolbox> {
    return McpToolbox.connect(
      specs.map((spec) => ({
        ...(spec.name === undefined ? {} : { name: spec.name }),
        transport: createStdioTransport({
          command: spec.command,
          args: [...(spec.args ?? [])],
          env: mergeEnvironment(getDefaultEnvironment(), spec.env ?? {}),
          stderr: options.stderr ?? 'inherit',
          ...(spec.cwd === undefined ? {} : { cwd: spec.cwd }),
        }),
      })),
      options,
    );
  }

  async call(
    name: string,
    args: Record<string, unknown>,
    options: { readonly signal: AbortSignal; readonly timeoutMs: number },
  ): Promise<ToolCallResult> {
    const entry = this.#byName.get(name);
    if (entry === undefined) throw new Error(`unknown tool ${name}`);
    const result = await entry.connection.client.callTool(
      { name: entry.spec.remoteName, arguments: args },
      { signal: options.signal, timeout: options.timeoutMs },
    );
    return { text: renderToolResult(result), isError: result.isError === true };
  }

  async close(): Promise<void> {
    await Promise.allSettled(this.#connections.map((connection) => connection.client.close()));
  }
}
