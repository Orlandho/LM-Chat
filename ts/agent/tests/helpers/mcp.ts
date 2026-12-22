// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { fileURLToPath } from 'node:url';
import { InMemoryTransport } from '@modelcontextprotocol/client';
import { McpToolbox } from '../../src/mcp.ts';
import { createTestServer } from '../fixtures/test-server.ts';

export const STDIO_SERVER = fileURLToPath(new URL('../fixtures/stdio-server.ts', import.meta.url));
export const ODD_SERVER = fileURLToPath(new URL('../fixtures/odd-server.ts', import.meta.url));

/** Connects a toolbox to the test server over an in-memory transport pair. */
export async function inMemoryToolbox(): Promise<McpToolbox> {
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  await createTestServer().connect(serverTransport);
  return McpToolbox.connect([{ transport: clientTransport }]);
}
