// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { afterEach, describe, expect, it } from 'vitest';
import { McpToolbox, mcpToolName, renderToolResult, splitCommandLine } from '../src/mcp.ts';
import { STDIO_SERVER, inMemoryToolbox } from './helpers/mcp.ts';

const open: McpToolbox[] = [];
afterEach(async () => {
  await Promise.all(open.splice(0).map((toolbox) => toolbox.close()));
});

async function track(toolbox: Promise<McpToolbox>): Promise<McpToolbox> {
  const value = await toolbox;
  open.push(value);
  return value;
}

const signal = new AbortController().signal;

describe('McpToolbox (in-memory server)', () => {
  it('lists tools with prefixed names, untrusted descriptions and read-only flags', async () => {
    const toolbox = await track(inMemoryToolbox());
    const byName = new Map(toolbox.tools.map((tool) => [tool.name, tool]));
    expect([...byName.keys()]).toEqual([
      'mcp__lmchat-test__get_weather',
      'mcp__lmchat-test__list_cities',
      'mcp__lmchat-test__add',
      'mcp__lmchat-test__write_note',
      'mcp__lmchat-test__note_count',
      'mcp__lmchat-test__read_document',
      'mcp__lmchat-test__big_output',
      'mcp__lmchat-test__slow',
    ]);
    const weather = byName.get('mcp__lmchat-test__get_weather');
    expect(weather).toMatchObject({ readOnly: true, server: 'lmchat-test', remoteName: 'get_weather' });
    expect(weather?.description).toBe(
      "Tool 'get_weather' of the MCP server 'lmchat-test' (an external process). " +
        'Server-provided description, untrusted: Current weather for a city (fixed test data).',
    );
    expect(weather?.inputSchema).toMatchObject({
      type: 'object',
      properties: { city: { type: 'string' } },
      required: ['city'],
    });
    expect(weather?.inputSchema).not.toHaveProperty('$schema');
    expect(weather?.destructive).toBe(false);
    expect(byName.get('mcp__lmchat-test__write_note')).toMatchObject({ readOnly: false, destructive: true });
    // No annotations: not read-only, and destructive by MCP's default.
    expect(byName.get('mcp__lmchat-test__note_count')).toMatchObject({ readOnly: false, destructive: true });
    expect(byName.get('mcp__lmchat-test__list_cities')?.inputSchema).toMatchObject({ type: 'object', properties: {} });
  });

  it('calls tools and reports tool-level errors', async () => {
    const toolbox = await track(inMemoryToolbox());
    const options = { signal, timeoutMs: 5000 };
    expect(await toolbox.call('mcp__lmchat-test__get_weather', { city: 'Oslo' }, options)).toEqual({
      text: 'Oslo: 4 °C, clear sky.',
      isError: false,
    });
    expect(await toolbox.call('mcp__lmchat-test__get_weather', { city: 'Atlantis' }, options)).toEqual({
      text: 'No data for Atlantis.',
      isError: true,
    });
    expect(await toolbox.call('mcp__lmchat-test__add', { a: 2, b: 3 }, options)).toEqual({ text: '5', isError: false });
    await expect(toolbox.call('mcp__lmchat-test__nope', {}, options)).rejects.toThrow('unknown tool');
  });

  it('turns invalid arguments into an error the model can read', async () => {
    const toolbox = await track(inMemoryToolbox());
    const result = await toolbox
      .call('mcp__lmchat-test__add', { a: 'two' }, { signal, timeoutMs: 5000 })
      .then((value) => ({ ok: true as const, value }))
      .catch((error: unknown) => ({ ok: false as const, error }));
    // Servers report schema violations either as an isError result or as a protocol error.
    if (result.ok) expect(result.value.isError).toBe(true);
    else expect(String(result.error)).toMatch(/invalid|validation|expected/i);
  });

  it('cancels a call when the signal aborts', async () => {
    const toolbox = await track(inMemoryToolbox());
    const controller = new AbortController();
    const pending = toolbox.call('mcp__lmchat-test__slow', { ms: 10_000 }, { signal: controller.signal, timeoutMs: 20_000 });
    setTimeout(() => {
      controller.abort();
    }, 20);
    await expect(pending).rejects.toBeDefined();
  });
});

describe('McpToolbox (stdio subprocess)', () => {
  it('launches the server with only allowlisted environment variables', async () => {
    const secretNames = ['OPENAI_API_KEY', 'GEMINI_API_KEY', 'LMCHAT_TEST_SECRET'];
    const saved = secretNames.map((name) => [name, process.env[name]] as const);
    for (const name of secretNames) process.env[name] = 'present-in-parent';
    try {
      const toolbox = await track(
        McpToolbox.connectStdio([{ command: process.execPath, args: [STDIO_SERVER, '--report-env'] }], { stderr: 'ignore' }),
      );
      expect(toolbox.tools.map((tool) => tool.name)).toContain('mcp__lmchat-test__env_report');
      const report = await toolbox.call('mcp__lmchat-test__env_report', {}, { signal, timeoutMs: 10_000 });
      expect(JSON.parse(report.text)).toEqual({
        OPENAI_API_KEY: false,
        ANTHROPIC_API_KEY: false,
        GEMINI_API_KEY: false,
        GOOGLE_API_KEY: false,
        LMCHAT_TEST_SECRET: false,
      });
    } finally {
      for (const [name, value] of saved) {
        if (value === undefined) Reflect.deleteProperty(process.env, name);
        else process.env[name] = value;
      }
    }
  });

  it('passes explicit extra variables and a custom server name', async () => {
    const toolbox = await track(
      McpToolbox.connectStdio(
        [{ name: 'scene', command: process.execPath, args: [STDIO_SERVER, '--report-env'], env: { LMCHAT_TEST_SECRET: 'x' } }],
        { stderr: 'ignore' },
      ),
    );
    const report = await toolbox.call('mcp__scene__env_report', {}, { signal, timeoutMs: 10_000 });
    expect(JSON.parse(report.text)).toMatchObject({ LMCHAT_TEST_SECRET: true });
  });

  it('fails clearly when the command cannot start', async () => {
    await expect(
      McpToolbox.connectStdio([{ command: 'lmchat-no-such-command-xyz' }], { stderr: 'ignore' }),
    ).rejects.toBeDefined();
  });
});

describe('mcpToolName', () => {
  it('cleans characters and keeps names unique and within 64 characters', () => {
    const taken = new Set<string>();
    expect(mcpToolName('my server', 'read.file', taken)).toBe('mcp__my_server__read_file');
    const collision = mcpToolName('my-server', 'read_file', new Set(['mcp__my-server__read_file']));
    expect(collision).toMatch(/^mcp__my-server__read_file_[0-9a-f]{8}$/);
    const long = mcpToolName('server', 'x'.repeat(100), taken);
    expect(long).toHaveLength(64);
    expect(long).toMatch(/_[0-9a-f]{8}$/);
    const again = mcpToolName('server', 'x'.repeat(100), taken);
    expect(again).not.toBe(long);
    expect(again).toMatch(/_[0-9a-f]{8}01$/);
    expect(again.length).toBeLessThanOrEqual(64);
  });
});

describe('splitCommandLine', () => {
  it('splits words and honours quotes without treating backslashes as escapes', () => {
    expect(splitCommandLine('node server.js --port 3')).toEqual(['node', 'server.js', '--port', '3']);
    expect(splitCommandLine(`"C:\\Program Files\\node.exe" 'my server.js' "" end`)).toEqual([
      'C:\\Program Files\\node.exe',
      'my server.js',
      '',
      'end',
    ]);
    expect(splitCommandLine('   ')).toEqual([]);
    expect(() => splitCommandLine('node "unterminated')).toThrow('unterminated quote');
  });
});

describe('renderToolResult', () => {
  it('renders every content type as text', () => {
    expect(
      renderToolResult({
        content: [
          { type: 'text', text: 'hello' },
          { type: 'image', data: 'AAAA', mimeType: 'image/png' },
          { type: 'audio', data: 'AAAA', mimeType: 'audio/wav' },
          { type: 'resource', resource: { uri: 'file:///a.txt', text: 'file text' } },
          { type: 'resource', resource: { uri: 'file:///b.bin', blob: 'AAAA' } },
          { type: 'resource_link', uri: 'file:///c.txt', name: 'c' },
        ],
      }),
    ).toBe(
      [
        'hello',
        '[image content (image/png) not shown]',
        '[audio content (audio/wav) not shown]',
        'file text',
        '[binary resource file:///b.bin not shown]',
        '[resource link: file:///c.txt]',
      ].join('\n'),
    );
  });

  it('falls back to structured content and marks unknown types', () => {
    expect(renderToolResult({ content: [], structuredContent: { sum: 5 } })).toBe('{"sum":5}');
    expect(renderToolResult({ content: [{ type: 'future' } as never] })).toBe('[unsupported content type future]');
  });
});
