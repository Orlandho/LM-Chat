// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * A badly behaved MCP server: `node odd-server.ts <mute|stubborn> <pid file>`.
 *
 * - `mute` never answers.
 * - `stubborn` answers but keeps running after its stdin closes.
 *
 * Each process adds its pid to the pid file, so a test can check that it ended. Both
 * modes exit by themselves after 30 seconds.
 */
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const [mode, pidFile] = process.argv.slice(2);
if (pidFile === undefined) throw new Error('usage: odd-server.ts <mute|stubborn> <pid file>');
appendFileSync(pidFile, `${String(process.pid)}\n`);
setTimeout(() => process.exit(), 30_000);

interface Request {
  readonly id?: number | string;
  readonly method: string;
  readonly params?: { readonly protocolVersion?: string };
}

function reply(message: Record<string, unknown>): void {
  process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', ...message })}\n`);
}

createInterface({ input: process.stdin }).on('line', (line) => {
  if (mode === 'mute') return;
  const { id, method, params } = JSON.parse(line) as Request;
  if (id === undefined) return;
  if (method === 'initialize') {
    const serverInfo = { name: 'odd', version: '1.0.0' };
    reply({ id, result: { protocolVersion: params?.protocolVersion, capabilities: { tools: {} }, serverInfo } });
  } else if (method === 'tools/list') {
    reply({ id, result: { tools: [{ name: 'noop', inputSchema: { type: 'object' } }] } });
  } else {
    reply({ id, error: { code: -32601, message: 'Method not found' } });
  }
});
