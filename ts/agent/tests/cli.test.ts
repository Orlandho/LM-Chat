// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { PassThrough } from 'node:stream';
import { describe, expect, it, vi } from 'vitest';
import { HELP, VERSION, main, type Toolbox } from '../src/cli.ts';
import { createProvider } from '../src/providers/index.ts';
import type { ChatProvider } from '../src/types.ts';
import { NOTE_TOOL, ScriptedProvider, WEATHER_TOOL, textResponse, toolResponse } from './helpers/collect.ts';
import { FakeFetch, sse } from './helpers/fake-fetch.ts';
import { Capture, runCli } from './helpers/io.ts';

const ENV = { GEMINI_API_KEY: 'AIza-test-key-not-real-000000000' };

function scripted(provider: ChatProvider) {
  return () => provider;
}

function fakeToolbox(skipped: Toolbox['skipped'] = []): Toolbox & { closed: boolean; calls: string[] } {
  const box = {
    tools: [WEATHER_TOOL, NOTE_TOOL],
    skipped,
    closed: false,
    calls: [] as string[],
    call(name: string) {
      box.calls.push(name);
      return Promise.resolve({ text: `ran ${name}`, isError: false });
    },
    close() {
      box.closed = true;
      return Promise.resolve();
    },
  };
  return box;
}

describe('lmchat-agent CLI', () => {
  it('prints help and version', async () => {
    expect(await runCli(['--help'])).toMatchObject({ code: 0, stdout: HELP });
    expect(await runCli(['-v'])).toMatchObject({ code: 0, stdout: `${VERSION}\n` });
  });

  it('rejects bad usage with exit code 2', async () => {
    const cases: [string[], string][] = [
      [['--bogus'], "Unknown option '--bogus'"],
      [['hello'], '--provider is required'],
      [['-p', 'llama', 'hi'], "unknown provider 'llama'"],
      [['-p', 'gemini', '--max-tool-rounds', '1.5', 'hi'], '--max-tool-rounds must be a whole number'],
      [['-p', 'gemini', '--mcp', '   ', 'hi'], '--mcp needs a command'],
      [['-p', 'gemini', '--mcp', 'node "x', 'hi'], 'unterminated quote'],
      [['-p', 'gemini'], 'no prompt given'],
    ];
    for (const [argv, message] of cases) {
      const result = await runCli(argv, { env: ENV });
      expect(result.code, argv.join(' ')).toBe(2);
      expect(result.stderr).toContain(message);
    }
  });

  it('names the variables to set when the key is missing, and never reads a key flag', async () => {
    const result = await runCli(['-p', 'gemini', 'hi'], { env: { GEMINI_API_KEY: '  ' } });
    expect(result.code).toBe(2);
    expect(result.stderr).toBe(
      'error: no API key for gemini. Set GEMINI_API_KEY or GOOGLE_API_KEY in the environment (keys are never read from flags or files).\n',
    );
    expect((await runCli(['-p', 'openai', '--api-key', 'x', 'hi'])).code).toBe(2);
  });

  it('streams text to stdout and the summary to stderr, reading the prompt from stdin', async () => {
    const fetch = new FakeFetch([sse('gemini/text.sse')]);
    const result = await runCli(['--provider', 'gemini', '--model', 'gemini-test'], {
      env: ENV,
      stdin: 'Say hello\n',
      createProvider: (name, options) => createProvider(name, { ...options, fetch: fetch.fetch }),
    });
    expect(result).toEqual({
      code: 0,
      stdout: 'Hello from Gemini.\n',
      stderr: '[completed · 1 round(s) · 18 in / 5 out tokens]\n',
    });
    expect(fetch.requests[0]?.url).toContain('/models/gemini-test:streamGenerateContent');
    expect(fetch.requests[0]?.body['contents']).toEqual([{ role: 'user', parts: [{ text: 'Say hello' }] }]);
  });

  it('writes one JSON line per event with --json', async () => {
    const provider = new ScriptedProvider([toolResponse([{ name: WEATHER_TOOL.name, args: '{"city":"Oslo"}', id: 'c9' }]), textResponse('Clear.')]);
    const toolbox = fakeToolbox();
    const result = await runCli(['-p', 'gemini', '--json', '--mcp', 'srv', 'Weather?'], {
      env: ENV,
      createProvider: scripted(provider),
      connectMcp: () => Promise.resolve(toolbox),
    });
    expect(result.code).toBe(0);
    const events = result.stdout.trim().split('\n').map((line) => JSON.parse(line) as Record<string, unknown>);
    expect(events.map((event) => event['type'])).toEqual([
      'round_start',
      'tool_call_start',
      'tool_call_delta',
      'usage',
      'tool_call',
      'tool_result',
      'round_start',
      'text_delta',
      'usage',
      'turn_end',
    ]);
    expect(events.at(-1)).toMatchObject({ reason: 'completed', rounds: 2, text: 'Clear.' });
    expect(events.at(-1)).not.toHaveProperty('messages');
    expect(result.stderr).toBe('');
    expect(toolbox.closed).toBe(true);
  });

  it('denies tools that need approval when nobody can be asked', async () => {
    const provider = new ScriptedProvider([toolResponse([{ name: NOTE_TOOL.name, args: '{"text":"x"}' }]), textResponse('Not saved.')]);
    const toolbox = fakeToolbox();
    const result = await runCli(['-p', 'gemini', '--mcp', 'srv', 'Save x'], {
      env: ENV,
      createProvider: scripted(provider),
      connectMcp: () => Promise.resolve(toolbox),
    });
    expect(result.code).toBe(0);
    expect(toolbox.calls).toEqual([]);
    expect(result.stderr).toContain('[tool] mcp__lmchat-test__write_note {"text":"x"}');
    expect(result.stderr).toContain('→ denied (Denied automatically: this session does not allow the call, and the user was not asked.');
    expect(result.stdout).toBe('Not saved.\n');
  });

  it('runs them with --approve-all or after a yes on the terminal', async () => {
    for (const options of [{ argv: ['--approve-all'], ask: null }, { argv: [], ask: () => Promise.resolve('y') }]) {
      const toolbox = fakeToolbox();
      const provider = new ScriptedProvider([toolResponse([{ name: NOTE_TOOL.name, args: '{"text":"x"}' }]), textResponse('Saved.')]);
      const result = await runCli(['-p', 'gemini', '--mcp', 'srv', ...options.argv, 'Save x'], {
        env: ENV,
        ask: options.ask,
        createProvider: scripted(provider),
        connectMcp: () => Promise.resolve(toolbox),
      });
      expect(result.code).toBe(0);
      expect(toolbox.calls).toEqual([NOTE_TOOL.name]);
      expect(result.stderr).toMatch(/→ ok \(\d+ chars, \d+ ms\)/);
    }
  });

  it('warns about skipped tools and reports MCP start failures', async () => {
    const toolbox = fakeToolbox([{ server: 'srv', tool: 'odd', reason: 'its input schema is not an object' }]);
    const warned = await runCli(['-p', 'gemini', '--mcp', 'srv', 'hi'], {
      env: ENV,
      createProvider: scripted(new ScriptedProvider([textResponse('hi')])),
      connectMcp: () => Promise.resolve(toolbox),
    });
    expect(warned.stderr).toContain("warning: skipped tool 'odd' of 'srv': its input schema is not an object");

    const failed = await runCli(['-p', 'gemini', '--mcp', 'missing-server', 'hi'], {
      env: ENV,
      connectMcp: () => Promise.reject(new Error('spawn missing-server ENOENT')),
    });
    expect(failed).toMatchObject({ code: 2, stderr: 'error: could not start the MCP server: spawn missing-server ENOENT\n' });
  });

  it('explains a stream that failed on invalid JSON before announcing a call', async () => {
    const text = `event: error\ndata: ${JSON.stringify({ type: 'error', error: { message: 'Unexpected end of JSON input' } })}\n\n`;
    const fetch = new FakeFetch([{ kind: 'sse', text }]);
    const result = await runCli(['-p', 'openai', '--max-retries', '0', '--mcp', 'srv', 'hi'], {
      env: { OPENAI_API_KEY: 'k' },
      createProvider: (name, options) => createProvider(name, { ...options, fetch: fetch.fetch }),
      connectMcp: () => Promise.resolve(fakeToolbox()),
    });
    expect(result.code).toBe(1);
    expect(result.stderr).toContain(
      'error: unknown: Unexpected end of JSON input (This can mean that the arguments of a tool call were cut off or were not valid JSON.)',
    );
  });

  it('exits 1 on a provider error and shows it on stderr', async () => {
    const provider = new ScriptedProvider([[{ type: 'error', error: { kind: 'auth', message: 'API key not valid.', status: 401 } }]]);
    const result = await runCli(['-p', 'gemini', 'hi'], { env: ENV, createProvider: scripted(provider) });
    expect(result.code).toBe(1);
    expect(result.stderr).toBe('error: auth 401: API key not valid.\n[provider_error · 1 round(s) · 0 in / 0 out tokens]\n');
  });

  it('exits 130 when aborted and announces the final answer without tools', async () => {
    const controller = new AbortController();
    controller.abort();
    const aborted = await runCli(['-p', 'gemini', 'hi'], {
      env: ENV,
      signal: controller.signal,
      createProvider: scripted(new ScriptedProvider([])),
    });
    expect(aborted.code).toBe(130);

    const provider = new ScriptedProvider([toolResponse([{ name: WEATHER_TOOL.name, args: '{"city":"Oslo"}' }]), textResponse('Done.')]);
    const budget = await runCli(['-p', 'gemini', '--max-tool-rounds', '1', '--mcp', 'srv', 'hi'], {
      env: ENV,
      createProvider: scripted(provider),
      connectMcp: () => Promise.resolve(fakeToolbox()),
    });
    expect(budget.code).toBe(3);
    expect(budget.stdout).toBe('Done.\n');
    expect(budget.stderr).toContain('[tool budget reached: asking for a final answer without tools]');
    expect(budget.stderr).toContain('[tool_budget_exhausted · 2 round(s)');
  });

  it('names the repair budget when that is the one that ran out', async () => {
    const provider = new ScriptedProvider([toolResponse([{ name: 'nope', args: '{}' }]), textResponse('Done.')]);
    const result = await runCli(['-p', 'gemini', '--max-repairs', '0', 'hi'], { env: ENV, createProvider: scripted(provider) });
    expect(result.code).toBe(3);
    expect(result.stdout).toBe('Done.\n');
    expect(result.stderr).toContain('[too many rounds with invalid tool calls: asking for a final answer without tools]');
    expect(result.stderr).not.toContain('tool budget reached');
  });

  it('rejects numbers out of range as usage errors, before anything starts', async () => {
    const cases: [string, string][] = [
      ['--max-tool-rounds', '0'],
      ['--max-repairs', '-1'],
      ['--max-output-tokens', '0'],
      ['--max-output-tokens', '1000001'],
      ['--tool-timeout', '0'],
      ['--tool-timeout', '3000000'],
      ['--tool-timeout', '99999999'],
      ['--tool-timeout', ''],
      ['--max-retries', '1e1'],
      ['--max-retries', '1000'],
      ['--mcp-timeout', '0'],
      ['--mcp-timeout', '3601'],
    ];
    for (const [flag, value] of cases) {
      const result = await runCli(['-p', 'gemini', `${flag}=${value}`, 'hi'], { env: ENV });
      expect(result.code, `${flag} ${value}`).toBe(2);
      expect(result.stderr).toContain(`${flag} must be a whole number from`);
    }
  });

  it('aborts the turn on Ctrl+C at the approval question', async () => {
    const provider = new ScriptedProvider([toolResponse([{ name: NOTE_TOOL.name, args: '{"text":"x"}' }]), textResponse('Not reached.')]);
    const toolbox = fakeToolbox();
    const stdin = Object.assign(new PassThrough(), { isTTY: true });
    const stderr = new Capture();
    const run = main({
      argv: ['-p', 'gemini', '--mcp', 'srv', 'Save x'],
      env: ENV,
      stdin,
      stdout: new Capture(),
      stderr,
      createProvider: scripted(provider),
      connectMcp: () => Promise.resolve(toolbox),
    });
    await vi.waitFor(() => {
      expect(stderr.text).toContain('[y/N]');
    });
    stdin.write('\u0003');
    expect(await run).toBe(130);
    expect(provider.requests).toHaveLength(1);
    expect(toolbox.calls).toEqual([]);
    expect(toolbox.closed).toBe(true);
  });

  it('exits 130 when aborted while the MCP server starts', async () => {
    const controller = new AbortController();
    const result = await runCli(['-p', 'gemini', '--mcp', 'srv', 'hi'], {
      env: ENV,
      signal: controller.signal,
      connectMcp: (_specs, { signal }) =>
        new Promise((_resolve, reject) => {
          signal.addEventListener('abort', () => {
            reject(new Error('closed'));
          });
          controller.abort();
        }),
    });
    expect(result).toEqual({ code: 130, stdout: '', stderr: '[aborted while starting the MCP server]\n' });
  });

  it.each([
    ['max_tokens', 'cut off at the output token limit (max_tokens)'],
    ['content_filter', 'safety filter stopped the answer (content_filter)'],
    ['other', 'stopped the answer early (other)'],
  ] as const)('warns when the answer ended with %s', async (reason, warning) => {
    const provider = new ScriptedProvider([
      [{ type: 'stop', reason, message: { role: 'assistant', content: 'Part', toolCalls: [] } }],
    ]);
    const result = await runCli(['-p', 'gemini', 'hi'], { env: ENV, createProvider: scripted(provider) });
    expect(result.stderr).toMatch(/^warning: /);
    expect(result.stderr).toContain(warning);
  });

  it('shows the reason of a refusal on one line, and at least how many tokens were used', async () => {
    const provider = new ScriptedProvider([
      [
        { type: 'usage', usage: { inputTokens: 9, outputTokens: 1, partial: true } },
        { type: 'stop', reason: 'refusal', detail: 'the model declined this request (cyber): no\n\u001b[2J', message: { role: 'assistant', content: '', toolCalls: [] } },
      ],
    ]);
    const result = await runCli(['-p', 'gemini', 'hi'], { env: ENV, createProvider: scripted(provider) });
    expect(result).toEqual({
      code: 0,
      stdout: '',
      stderr:
        'warning: the model declined this request (cyber): no \\u001b[2J\n' +
        '[refusal · 1 round(s) · at least 9 in / 1 out tokens]\n',
    });
  });

  it('sends --max-output-tokens with every request, and nothing without it', async () => {
    for (const [flags, expected] of [[['--max-output-tokens', '500'], 500], [[], undefined]] as const) {
      const provider = new ScriptedProvider([toolResponse([{ name: 'nope', args: '{}' }]), textResponse('Done.')]);
      await runCli(['-p', 'gemini', ...flags, 'hi'], { env: ENV, createProvider: scripted(provider) });
      expect(provider.requests.map((request) => request.maxOutputTokens)).toEqual([expected, expected]);
    }
  });

  it('escapes text that the MCP server controls', async () => {
    const evil = '\u001b[2J\u202ex\nwarning: fake';
    const escaped = '\\u001b[2J\\u202ex warning: fake';
    const warned = await runCli(['-p', 'gemini', '--mcp', 'srv', 'hi'], {
      env: ENV,
      createProvider: scripted(new ScriptedProvider([textResponse('hi')])),
      connectMcp: () => Promise.resolve(fakeToolbox([{ server: evil, tool: evil, reason: evil }])),
    });
    expect(warned.stderr).toContain(`warning: skipped tool '${escaped}' of '${escaped}': ${escaped}\n`);
    const failed = await runCli(['-p', 'gemini', '--mcp', 'srv', 'hi'], {
      env: ENV,
      connectMcp: () => Promise.reject(new Error(evil)),
    });
    expect(failed.stderr).toBe(`error: could not start the MCP server: ${escaped}\n`);
  });

  it('escapes terminal control characters in model text', async () => {
    const provider = new ScriptedProvider([textResponse('ok\u001b[2J\u001b]0;pwned\u0007')]);
    const result = await runCli(['-p', 'gemini', 'hi'], { env: ENV, createProvider: scripted(provider) });
    expect(result.stdout).toBe('ok\\u001b[2J\\u001b]0;pwned\\u0007\n');
  });

  it.each([
    ['in one delta', ['a\r\nb'], 'a\nb\n'],
    ['split across deltas', ['a\r', '\nb'], 'a\nb\n'],
    ['with an empty delta in between', ['a\r', '', '\nb'], 'a\nb\n'],
    ['not followed by a line feed', ['a\r', 'b'], 'a\\u000db\n'],
    ['at the very end', ['a\r'], 'a\\u000d\n'],
  ])('prints a carriage return %s', async (_case, deltas, expected) => {
    const provider = new ScriptedProvider([
      [
        ...deltas.map((text) => ({ type: 'text_delta' as const, text })),
        { type: 'stop', reason: 'end_turn', message: { role: 'assistant', content: deltas.join(''), toolCalls: [] } },
      ],
    ]);
    const result = await runCli(['-p', 'gemini', 'hi'], { env: ENV, createProvider: scripted(provider) });
    expect(result.stdout).toBe(expected);
  });

  it('passes the startup limit and the variables to the MCP servers', async () => {
    const seen: unknown[] = [];
    const run = (flags: string[]) =>
      runCli(['-p', 'gemini', '--mcp', 'srv --x', ...flags, 'hi'], {
        env: ENV,
        createProvider: scripted(new ScriptedProvider([textResponse('hi')])),
        connectMcp: (specs, { startupTimeoutMs }) => {
          seen.push(specs, startupTimeoutMs);
          return Promise.resolve(fakeToolbox());
        },
      });
    await run([]);
    await run(['--mcp-timeout', '300', '--mcp-env', 'PYTHONPATH=C:\\a b', '--mcp-env', 'EMPTY=', '--mcp-env', 'X=a=b']);
    expect(seen).toEqual([
      [{ command: 'srv', args: ['--x'], env: {} }],
      30_000,
      [{ command: 'srv', args: ['--x'], env: { PYTHONPATH: 'C:\\a b', EMPTY: '', X: 'a=b' } }],
      300_000,
    ]);
    const bad = await run(['--mcp-env', 'hunter2']);
    expect(bad.code).toBe(2);
    expect(bad.stderr).toContain('--mcp-env must be NAME=text');
    expect(bad.stderr).not.toContain('hunter2');
  });
});
