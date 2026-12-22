// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { PassThrough } from 'node:stream';
import { describe, expect, it, vi } from 'vitest';
import { MAX_REVIEW_CHARS, NOT_ASKED_TEXT, createApprovalPolicy, formatApprovalQuestion, terminalAsk, type Ask } from '../src/approval.ts';
import { kindForStatus, redact, toProviderError } from '../src/providers/errors.ts';
import { API_KEY_ENV, DEFAULT_MODELS, PROVIDER_NAMES, apiKeyFromEnv, createProvider, isProviderName } from '../src/providers/index.ts';
import { normalizeInputSchema, toAnthropicTool, toGeminiDeclaration, toOpenAITool } from '../src/schema.ts';
import { revealHidden, safeForTerminal } from '../src/terminal.ts';
import type { ApprovalRequest } from '../src/loop.ts';
import type { ProviderName } from '../src/types.ts';
import { NOTE_TOOL, WEATHER_TOOL } from './helpers/collect.ts';
import { Capture } from './helpers/io.ts';

const signal = new AbortController().signal;

describe('schema mapping', () => {
  const schema = {
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    type: 'object',
    properties: { city: { type: 'string', description: 'City' }, units: { enum: ['c', 'f'] } },
    required: ['city'],
    additionalProperties: false,
  };

  it('normalizes MCP input schemas', () => {
    expect(normalizeInputSchema(schema)).toEqual({
      type: 'object',
      properties: schema.properties,
      required: ['city'],
      additionalProperties: false,
    });
    expect(normalizeInputSchema(undefined)).toEqual({ type: 'object', properties: {} });
    expect(normalizeInputSchema({ properties: null })).toEqual({ type: 'object', properties: {} });
    expect(normalizeInputSchema({ type: 'array' })).toBeUndefined();
    expect(normalizeInputSchema([1])).toBeUndefined();
    expect(normalizeInputSchema('object')).toBeUndefined();
  });

  it('maps one tool to each provider format', () => {
    const tool = { ...WEATHER_TOOL, inputSchema: normalizeInputSchema(schema) ?? {} };
    expect(toOpenAITool(tool)).toEqual({
      type: 'function',
      name: tool.name,
      description: tool.description,
      parameters: tool.inputSchema,
      strict: false,
    });
    expect(toAnthropicTool(tool)).toEqual({
      name: tool.name,
      description: tool.description,
      input_schema: tool.inputSchema,
      eager_input_streaming: true,
    });
    expect(toGeminiDeclaration(tool)).toEqual({
      name: tool.name,
      description: tool.description,
      parametersJsonSchema: tool.inputSchema,
    });
  });

  it('passes nested anyOf, enum and additionalProperties to every provider unchanged', () => {
    const op = (name: string, field: string) => ({
      type: 'object',
      properties: { action: { type: 'string', enum: [name] }, [field]: { type: 'string' } },
      required: ['action', field],
      additionalProperties: false,
    });
    const batch = {
      type: 'object',
      properties: { ops: { type: 'array', items: { anyOf: [op('create_prim', 'path'), op('bind_material', 'material_path')] } } },
      required: ['ops'],
    };
    const tool = { ...WEATHER_TOOL, inputSchema: normalizeInputSchema(batch) ?? {} };
    expect(toOpenAITool(tool).parameters).toEqual(batch);
    expect(toAnthropicTool(tool).input_schema).toEqual(batch);
    expect(toGeminiDeclaration(tool).parametersJsonSchema).toEqual(batch);
  });
});

describe('approval policy', () => {
  const request = (tool = NOTE_TOOL, args: Record<string, unknown> = { text: 'hi' }): ApprovalRequest => ({
    tool,
    callId: 'c1',
    arguments: args,
  });

  it('never asks for read-only tools', async () => {
    const policy = createApprovalPolicy({ approveAll: false });
    expect(await policy(request(WEATHER_TOOL), signal)).toBe(true);
  });

  it('approves everything with --approve-all', async () => {
    expect(await createApprovalPolicy({ approveAll: true })(request(), signal)).toBe(true);
  });

  it('denies when there is no terminal to ask on', async () => {
    expect(await createApprovalPolicy({ approveAll: false })(request(), signal)).toBe(NOT_ASKED_TEXT);
  });

  it('asks y/N and accepts only an explicit yes', async () => {
    const questions: string[] = [];
    const answers = ['y', ' YES ', '', 'n', 'yes please'];
    const ask: Ask = (question) => {
      questions.push(question);
      return Promise.resolve(answers.shift() ?? '');
    };
    const policy = createApprovalPolicy({ approveAll: false, ask });
    const results = [];
    for (let i = 0; i < 5; i += 1) results.push(await policy(request(), signal));
    expect(results).toEqual([true, true, false, false, false]);
    expect(questions[0]).toBe(
      'Tool mcp__lmchat-test__write_note (may change or delete data) with arguments:\n' +
        '{"text":"hi"}\n' +
        'Allow mcp__lmchat-test__write_note? [y/N] ',
    );
  });

  it('shows every argument, however long the first one is', () => {
    const question = formatApprovalQuestion(
      request({ ...NOTE_TOOL, destructive: false }, { note: 'z'.repeat(15_000), command: 'rm -rf /' }),
    );
    expect(question).toContain('(changes state)');
    expect(question).toContain('"command":"rm -rf /"}\nAllow ');
  });

  it('denies a call too long to review without asking', async () => {
    const ask = vi.fn<Ask>(() => Promise.resolve('y'));
    const policy = createApprovalPolicy({ approveAll: false, ask });
    const answer = await policy(request(NOTE_TOOL, { note: 'z'.repeat(MAX_REVIEW_CHARS), command: 'rm -rf /' }), signal);
    expect(answer).toMatch(/^Denied: the arguments are too long to review/);
    expect(ask).not.toHaveBeenCalled();
    // Escapes count: what matters is the length on screen.
    expect(formatApprovalQuestion(request(NOTE_TOOL, { note: '\u200b'.repeat(MAX_REVIEW_CHARS / 5) }))).toBeUndefined();
  });

  it('escapes controls and invisible characters in the question', () => {
    const hidden = ['\u001b', '\r', '\u007f', '\u009b', '\u202e', '\u2066', '\u2069', '\u200b', '\u2028', '\ufeff', '\u{e0041}'];
    const question = formatApprovalQuestion(
      request({ ...NOTE_TOOL, name: `safe\u202e` }, { [`k\u200b`]: `a${hidden.join('')}b` }),
    );
    for (const char of hidden) expect(question?.includes(char), JSON.stringify(char)).toBe(false);
    expect(question).toContain('Tool safe\\u202e (');
    expect(question).toContain('"k\\u200b"');
    expect(question).toContain('\\u007f\\u009b\\u202e\\u2066\\u2069\\u200b\\u2028\\ufeff\\U000e0041b"');
  });

  it('asks on an interactive terminal only', async () => {
    const plain = new PassThrough();
    expect(terminalAsk(plain, new PassThrough())).toBeUndefined();

    const input = Object.assign(new PassThrough(), { isTTY: true });
    const output = new PassThrough();
    const ask = terminalAsk(input, output);
    expect(ask).toBeDefined();
    const answer = ask?.('Allow? ', signal);
    input.write('y\n');
    expect(await answer).toBe('y');
  });

  it('reports Ctrl+C at the question and denies the call', async () => {
    const input = Object.assign(new PassThrough(), { isTTY: true });
    const onInterrupt = vi.fn();
    const answer = terminalAsk(input, new PassThrough(), onInterrupt)?.('Allow? ', signal);
    input.write('\u0003');
    expect(await answer).toBeUndefined();
    expect(onInterrupt).toHaveBeenCalledOnce();
  });

  it('denies when the input ends, and on every later question', async () => {
    const input = Object.assign(new PassThrough(), { isTTY: true });
    const ask = terminalAsk(input, new PassThrough());
    const answer = ask?.('Allow? ', signal);
    input.end();
    expect(await answer).toBeUndefined();
    expect(await ask?.('Allow? ', signal)).toBeUndefined();
  });

  it.each([undefined, new Error('EIO')])('denies when the input is destroyed (%s), and on every later question', async (error) => {
    const input = Object.assign(new PassThrough(), { isTTY: true });
    const ask = terminalAsk(input, new PassThrough());
    const answer = ask?.('Allow? ', signal);
    input.destroy(error);
    expect(await answer).toBeUndefined();
    expect(await ask?.('Allow? ', signal)).toBeUndefined();
  });

  it('handles an input error between two questions, and says so once', async () => {
    const input = Object.assign(new PassThrough({ autoDestroy: false }), { isTTY: true });
    const output = new Capture();
    const ask = terminalAsk(input, output);
    const answer = ask?.('Allow? ', signal);
    input.write('y\n');
    expect(await answer).toBe('y');
    // Without a listener, each of these would be an uncaught exception.
    input.emit('error', new Error('read EIO'));
    input.emit('error', new Error('read EIO'));
    if (ask === undefined) throw new Error('no terminal');
    const policy = createApprovalPolicy({ approveAll: false, ask });
    expect(await policy(request(NOTE_TOOL, {}), signal)).toBe(NOT_ASKED_TEXT);
    expect(output.text.match(/terminal input failed: read EIO; calls that need approval are denied/g)).toHaveLength(1);
  });
});

describe('terminal text', () => {
  it('escapes DEL, C1 controls and bidirectional overrides but keeps emoji joiners in prose', () => {
    expect(safeForTerminal('a\u007f\u0085\u009b2Jb')).toBe('a\\u007f\\u0085\\u009b2Jb');
    expect(safeForTerminal('x\u202ey\u2066z\u2028')).toBe('x\\u202ey\\u2066z\\u2028');
    const family = '👩\u200d👧 ❤\ufe0f\tok\n';
    expect(safeForTerminal(family)).toBe(family);
    expect(revealHidden(family)).toBe('👩\\u200d👧 ❤\\ufe0f\tok\n');
  });

  it('escapes lone surrogates only', () => {
    expect(revealHidden('😀\ud83d')).toBe('😀\\ud83d');
  });
});

describe('provider errors', () => {
  it('redacts credentials and caps the length', () => {
    expect(redact('key sk-proj-abcdefghijkl and AIzaSyA0123456789abcdefghijklmnop')).toBe(
      'key [REDACTED] and [REDACTED]',
    );
    expect(redact('https://x/y?key=secret123&alt=sse')).toBe('https://x/y?key=[REDACTED]&alt=sse');
    expect(redact('Authorization: Bearer abcdefghijklmnop')).toBe('Authorization: Bearer [REDACTED]');
    expect(redact('x'.repeat(600))).toHaveLength(501);
  });

  it('redacts the configured key even when it matches no pattern', () => {
    const key = 'custom/gateway.key+1';
    expect(redact(`bad key ${key} (${key})`, key)).toBe('bad key [REDACTED] ([REDACTED])');
    expect(toProviderError(new Error(`${'x'.repeat(490)} ${key}`), undefined, key).message).not.toContain('custom');
  });

  it('classifies HTTP status codes', () => {
    expect([400, 401, 403, 404, 408, 413, 429, 500, 503, 504, 529, 302].map(kindForStatus)).toEqual([
      'bad_request',
      'auth',
      'permission',
      'not_found',
      'timeout',
      'bad_request',
      'rate_limit',
      'server',
      'overloaded',
      'timeout',
      'overloaded',
      'unknown',
    ]);
  });

  it('classifies thrown errors by status, class and type', () => {
    class APIConnectionTimeoutError extends Error {}
    class APIConnectionError extends Error {}
    const withHeaders = Object.assign(new Error('slow'), {
      status: 429,
      headers: new Headers({ 'retry-after': new Date(Date.now() + 5000).toUTCString() }),
    });
    const info = toProviderError(withHeaders);
    expect(info.kind).toBe('rate_limit');
    expect(info.retryAfterSeconds).toBeGreaterThan(2);
    expect(toProviderError(Object.assign(new Error('x'), { status: 500, headers: new Headers({ 'retry-after': 'soon' }) })))
      .toEqual({ kind: 'server', message: 'x', status: 500 });
    expect(toProviderError(new APIConnectionTimeoutError('t')).kind).toBe('timeout');
    expect(toProviderError(new APIConnectionError('c')).kind).toBe('connection');
    expect(toProviderError(new TypeError('fetch failed')).kind).toBe('connection');
    expect(toProviderError(new SyntaxError('bad json')).kind).toBe('protocol');
    expect(toProviderError(Object.assign(new Error('o'), { type: 'overloaded_error' })).kind).toBe('overloaded');
    expect(toProviderError(Object.assign(new Error('r'), { type: 'rate_limit_error' })).kind).toBe('rate_limit');
    expect(toProviderError(Object.assign(new Error('a'), { type: 'api_error' })).kind).toBe('server');
    expect(toProviderError(Object.assign(new Error('s'), { code: 'server_error' })).kind).toBe('server');
    expect(toProviderError(new DOMException('x', 'AbortError')).kind).toBe('aborted');
    expect(toProviderError('plain string')).toEqual({ kind: 'unknown', message: 'plain string' });
    const aborted = new AbortController();
    aborted.abort();
    expect(toProviderError(new Error('anything'), aborted.signal).kind).toBe('aborted');
  });
});

describe('provider factory', () => {
  it('knows the providers, their default models and key variables', () => {
    expect(isProviderName('gemini')).toBe(true);
    expect(isProviderName('llama')).toBe(false);
    expect(DEFAULT_MODELS).toEqual({ openai: 'gpt-6-luna', anthropic: 'claude-haiku-5-5', gemini: 'gemini-3.5-flash-lite' });
    expect(API_KEY_ENV.gemini).toEqual(['GEMINI_API_KEY', 'GOOGLE_API_KEY']);
  });

  it('reads keys only from the environment, ignoring empty values', () => {
    expect(apiKeyFromEnv('openai', { OPENAI_API_KEY: ' k ' })).toBe('k');
    expect(apiKeyFromEnv('gemini', { GEMINI_API_KEY: '', GOOGLE_API_KEY: 'g' })).toBe('g');
    expect(apiKeyFromEnv('anthropic', {})).toBeUndefined();
  });

  it('creates each provider with the default or a given model', () => {
    expect(createProvider('openai', { apiKey: 'k' }).model).toBe('gpt-6-luna');
    expect(createProvider('anthropic', { apiKey: 'k', model: 'claude-sonnet-5-5' })).toMatchObject({
      name: 'anthropic',
      model: 'claude-sonnet-5-5',
    });
    expect(createProvider('gemini', { apiKey: 'k', maxRetries: 2 }).name).toBe('gemini');
  });
});

describe('output limit', () => {
  it('is high for the vendors and fits a local context for any other server', () => {
    const limit = (name: ProviderName, baseURL?: string): number =>
      createProvider(name, { apiKey: 'k', ...(baseURL === undefined ? {} : { baseURL }) }).defaultMaxOutputTokens;
    vi.stubEnv('OPENAI_BASE_URL', undefined);
    vi.stubEnv('ANTHROPIC_BASE_URL', undefined);
    try {
      for (const name of PROVIDER_NAMES) expect(limit(name)).toBe(32_000);
      expect(limit('openai', 'https://eu.api.openai.com/v1')).toBe(32_000);
      for (const url of ['http://localhost:1234/v1', 'https://notopenai.com/v1', 'nonsense']) expect(limit('openai', url)).toBe(8192);
      vi.stubEnv('OPENAI_BASE_URL', 'http://localhost:1234/v1');
      vi.stubEnv('ANTHROPIC_BASE_URL', 'http://localhost:1234');
      expect([limit('openai'), limit('anthropic'), limit('gemini')]).toEqual([8192, 8192, 32_000]);
    } finally {
      vi.unstubAllEnvs();
    }
  });
});

describe('safeForTerminal', () => {
  it('keeps tabs and newlines and escapes other controls', () => {
    expect(safeForTerminal('a\tb\nc\u001b[31md\re\u009bf\u007f')).toBe('a\tb\nc\\u001b[31md\\u000de\\u009bf\\u007f');
  });
});
