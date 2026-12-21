// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { PassThrough } from 'node:stream';
import { describe, expect, it } from 'vitest';
import { createApprovalPolicy, formatApprovalQuestion, terminalAsk, type Ask } from '../src/approval.ts';
import { kindForStatus, redact, toProviderError } from '../src/providers/errors.ts';
import { API_KEY_ENV, DEFAULT_MODELS, apiKeyFromEnv, createProvider, isProviderName } from '../src/providers/index.ts';
import { normalizeInputSchema, toAnthropicTool, toGeminiDeclaration, toOpenAITool } from '../src/schema.ts';
import { safeForTerminal } from '../src/terminal.ts';
import type { ApprovalRequest } from '../src/loop.ts';
import { NOTE_TOOL, WEATHER_TOOL } from './helpers/collect.ts';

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
    expect(await createApprovalPolicy({ approveAll: false })(request(), signal)).toBe(false);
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
    expect(questions[0]).toBe('Allow mcp__lmchat-test__write_note (may change or delete data) {"text":"hi"}? [y/N] ');
  });

  it('escapes control characters and caps long arguments in the question', () => {
    const question = formatApprovalQuestion(
      request({ ...NOTE_TOOL, destructive: false }, { text: `\u001b[2K\rok${'z'.repeat(5000)}` }),
    );
    expect(question).toContain('(changes state)');
    expect(question).toContain('\\u001b[2K');
    expect(question).not.toContain('\u001b');
    expect(question).toContain('…');
    expect(question.length).toBeLessThan(4200);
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

describe('safeForTerminal', () => {
  it('keeps tabs and newlines and escapes other controls', () => {
    expect(safeForTerminal('a\tb\nc\u001b[31md\re\u009bf\u007f')).toBe('a\tb\nc\\u001b[31md\\u000de\\u009bf\\u007f');
  });
});
