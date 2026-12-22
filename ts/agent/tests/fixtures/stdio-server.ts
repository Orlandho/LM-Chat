// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Serves the test MCP server over stdio: `node tests/fixtures/stdio-server.ts`.
 * Node runs the TypeScript directly (type stripping). With `--report-env`, the
 * `env_report` tool tells whether provider keys reached this process (as booleans).
 */
import { StdioServerTransport } from '@modelcontextprotocol/server/stdio';
import { createTestServer } from './test-server.ts';

const server = createTestServer();

if (process.argv.includes('--report-env')) {
  server.registerTool(
    'env_report',
    { description: 'Reports which provider key variables are visible (true/false only).', annotations: { readOnlyHint: true } },
    () => {
      const names = ['OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY', 'LMCHAT_TEST_SECRET'];
      const visible = Object.fromEntries(names.map((name) => [name, process.env[name] !== undefined]));
      return { content: [{ type: 'text', text: JSON.stringify(visible) }] };
    },
  );
}

await server.connect(new StdioServerTransport());
