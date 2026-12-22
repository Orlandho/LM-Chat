// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from 'vitest';
import { OpenAIProvider, buildOpenAIRequest, toOpenAIInput } from '../../src/providers/openai.ts';
import { runAgent } from '../../src/loop.ts';
import type { AssistantMessage, StreamEvent } from '../../src/types.ts';
import { NOTE_TOOL, REQUEST, collect, lastOf, ofType } from '../helpers/collect.ts';
import { FakeFetch, jsonReply, sse } from '../helpers/fake-fetch.ts';

const KEY = 'sk-test-openai-0000000000';

function provider(fetch: FakeFetch, maxRetries = 0): OpenAIProvider {
  return new OpenAIProvider({ apiKey: KEY, model: 'gpt-6-luna', fetch: fetch.fetch, maxRetries });
}

describe('OpenAIProvider', () => {
  it('streams text, usage and a stop event, and sends a stateless Responses request', async () => {
    const fetch = new FakeFetch([sse('openai/text.sse')]);
    const events = await collect(provider(fetch).stream(REQUEST));

    expect(ofType(events, 'text_delta').map((event) => event.text)).toEqual(['Hello', ' from', ' OpenAI.']);
    expect(lastOf(events, 'usage').usage).toEqual({ inputTokens: 21, outputTokens: 6, cachedInputTokens: 4 });
    const stop = lastOf(events, 'stop');
    expect(stop.reason).toBe('end_turn');
    expect(stop.message.content).toBe('Hello from OpenAI.');
    expect(events.at(-1)?.type).toBe('stop');

    const [request] = fetch.requests;
    expect(request?.url).toBe('https://api.openai.com/v1/responses');
    expect(request?.headers.get('authorization')).toBe(`Bearer ${KEY}`);
    expect(request?.body).toMatchObject({
      model: 'gpt-6-luna',
      instructions: 'Be brief.',
      store: false,
      stream: true,
      include: ['reasoning.encrypted_content'],
      tool_choice: 'auto',
      input: [{ role: 'user', content: 'Weather in Paris?' }],
      tools: [
        {
          type: 'function',
          name: 'mcp__lmchat-test__get_weather',
          strict: false,
          parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
        },
      ],
    });
  });

  it('accumulates function-call argument deltas split across chunks and keeps reasoning for replay', async () => {
    const fetch = new FakeFetch([sse('openai/tool-call.sse', { chunkSize: 5 })]);
    const events = await collect(provider(fetch).stream(REQUEST));

    expect(ofType(events, 'tool_call_start')).toEqual([
      { type: 'tool_call_start', index: 0, id: 'call_weather_1', name: 'mcp__lmchat-test__get_weather' },
    ]);
    expect(ofType(events, 'tool_call_delta').map((event) => event.argumentsDelta).join('')).toBe('{"city":"Paris"}');
    expect(lastOf(events, 'tool_call_end').argumentsJson).toBe('{"city":"Paris"}');
    const stop = lastOf(events, 'stop');
    expect(stop.reason).toBe('tool_use');
    expect(stop.message.toolCalls).toEqual([
      { id: 'call_weather_1', name: 'mcp__lmchat-test__get_weather', argumentsJson: '{"city":"Paris"}' },
    ]);
    expect(lastOf(events, 'usage').usage).toEqual({ inputTokens: 120, outputTokens: 40, reasoningTokens: 24 });

    // The next request replays every output item (reasoning included) plus the call output.
    const input = toOpenAIInput([
      { role: 'user', content: 'Weather in Paris?' },
      stop.message,
      { role: 'tool', callId: 'call_weather_1', name: 'mcp__lmchat-test__get_weather', content: 'Rain', isError: false },
    ]);
    expect(input).toEqual([
      { role: 'user', content: 'Weather in Paris?' },
      { id: 'rs_1', type: 'reasoning', summary: [], encrypted_content: 'gAAAAB-reasoning-blob-1' },
      {
        id: 'fc_1',
        type: 'function_call',
        status: 'completed',
        arguments: '{"city":"Paris"}',
        call_id: 'call_weather_1',
        name: 'mcp__lmchat-test__get_weather',
      },
      { type: 'function_call_output', call_id: 'call_weather_1', output: 'Rain' },
    ]);
  });

  it('separates interleaved deltas of parallel calls', async () => {
    const fetch = new FakeFetch([sse('openai/parallel-tool-calls.sse', { chunkSize: 3 })]);
    const events = await collect(provider(fetch).stream(REQUEST));
    const ends = ofType(events, 'tool_call_end');
    expect(ends.map((event) => [event.index, event.id, event.argumentsJson])).toEqual([
      [0, 'call_a', '{"city":"Oslo"}'],
      [1, 'call_b', '{"a":2,"b":3}'],
    ]);
    const byIndex = new Map<number, string>();
    for (const delta of ofType(events, 'tool_call_delta')) {
      byIndex.set(delta.index, (byIndex.get(delta.index) ?? '') + delta.argumentsDelta);
    }
    expect(Object.fromEntries(byIndex)).toEqual({ 0: '{"city":"Oslo"}', 1: '{"a":2,"b":3}' });
    expect(lastOf(events, 'stop').message.toolCalls).toHaveLength(2);
  });

  it('reports response.failed as a server error', async () => {
    const events = await collect(provider(new FakeFetch([sse('openai/failed.sse')])).stream(REQUEST));
    expect(events.at(-1)).toEqual({
      type: 'error',
      error: { kind: 'server', message: 'The server had an error while processing your request.' },
    });
  });

  it('reports the tokens of a failed response, which show whether the limit was reached', async () => {
    const usage = { input_tokens: 9, input_tokens_details: { cached_tokens: 0 }, output_tokens: 8192, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: 8201 };
    const response = { id: 'r', object: 'response', status: 'failed', error: { code: 'server_error', message: 'Unexpected end of JSON input' }, output: [], usage };
    const text = `event: response.failed\ndata: ${JSON.stringify({ type: 'response.failed', sequence_number: 1, response })}\n\n`;
    const events = await collect(provider(new FakeFetch([{ kind: 'sse', text }])).stream(REQUEST));
    expect(lastOf(events, 'usage').usage).toMatchObject({ inputTokens: 9, outputTokens: 8192 });
    expect(events.at(-1)?.type).toBe('error');
  });

  it('reports an in-stream error event', async () => {
    const events = await collect(provider(new FakeFetch([sse('openai/error-event.sse')])).stream(REQUEST));
    const last = events.at(-1) as Extract<StreamEvent, { type: 'error' }>;
    expect(last.type).toBe('error');
    expect(last.error.message).toContain('Rate limit reached');
    expect(last.error.kind).toBe('rate_limit');
  });

  it('maps response.incomplete to max_tokens', async () => {
    const events = await collect(provider(new FakeFetch([sse('openai/incomplete.sse')])).stream(REQUEST));
    const stop = lastOf(events, 'stop');
    expect(stop.reason).toBe('max_tokens');
    expect(stop.message.content).toBe('A very long answer that');
  });

  it('maps a 429 to rate_limit with retry-after, without leaking the key', async () => {
    const fetch = new FakeFetch([
      jsonReply(
        429,
        { error: { message: `Rate limit exceeded for key ${KEY}.`, type: 'requests', code: 'rate_limit_exceeded' } },
        { 'retry-after': '7' },
      ),
    ]);
    const events = await collect(provider(fetch).stream(REQUEST));
    expect(events).toHaveLength(1);
    const error = lastOf(events, 'error').error;
    expect(error).toMatchObject({ kind: 'rate_limit', status: 429, retryAfterSeconds: 7 });
    expect(error.message).not.toContain(KEY);
    expect(error.message).toContain('[REDACTED]');
  });

  it('removes the configured key from an in-stream failure, whatever its format', async () => {
    const apiKey = 'gateway.key/without-known-prefix';
    const text = `event: response.failed\ndata: {"type":"response.failed","sequence_number":1,"response":{"id":"r","object":"response","status":"failed","error":{"code":"server_error","message":"bad key ${apiKey}"},"output":[]}}\n\n`;
    const fetch = new FakeFetch([{ kind: 'sse', text }]);
    const events = await collect(
      new OpenAIProvider({ apiKey, model: 'gpt-6-luna', fetch: fetch.fetch, maxRetries: 0 }).stream(REQUEST),
    );
    expect(lastOf(events, 'error').error.message).toBe('bad key [REDACTED]');
  });

  it('retries a 429 when retries are enabled', async () => {
    const fetch = new FakeFetch([
      jsonReply(429, { error: { message: 'slow down', code: 'rate_limit_exceeded' } }, { 'retry-after-ms': '1' }),
      sse('openai/text.sse'),
    ]);
    const events = await collect(provider(fetch, 1).stream(REQUEST));
    expect(lastOf(events, 'stop').message.content).toBe('Hello from OpenAI.');
    expect(fetch.requests).toHaveLength(2);
  });

  it('maps 401 to auth', async () => {
    const fetch = new FakeFetch([jsonReply(401, { error: { message: 'Incorrect API key provided.', code: 'invalid_api_key' } })]);
    const events = await collect(provider(fetch).stream(REQUEST));
    expect(lastOf(events, 'error').error).toMatchObject({ kind: 'auth', status: 401 });
  });

  it('ends with an aborted error when the signal fires mid-stream', async () => {
    const controller = new AbortController();
    const fetch = new FakeFetch([
      {
        kind: 'sse',
        text: 'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","sequence_number":1,"item_id":"m","output_index":0,"content_index":0,"delta":"Hi","logprobs":[]}\n\n',
        hang: true,
      },
    ]);
    const events: StreamEvent[] = [];
    for await (const event of provider(fetch).stream(REQUEST, controller.signal)) {
      events.push(event);
      if (event.type === 'text_delta') controller.abort();
    }
    expect(events.map((event) => event.type)).toEqual(['text_delta', 'error']);
    expect(lastOf(events, 'error').error.kind).toBe('aborted');
  });

  it('reports a stream that ends without response.completed as a protocol error', async () => {
    const fetch = new FakeFetch([
      {
        kind: 'sse',
        text: 'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","sequence_number":1,"item_id":"m","output_index":0,"content_index":0,"delta":"Hi","logprobs":[]}\n\n',
      },
    ]);
    const events = await collect(provider(fetch).stream(REQUEST));
    expect(lastOf(events, 'error').error.kind).toBe('protocol');
  });

  it('adds the notice to the instructions of that request, not to the input', () => {
    const request = buildOpenAIRequest('gpt-6-luna', { ...REQUEST, notice: 'No more tools.' });
    expect(request.instructions).toBe('Be brief.\n\nNo more tools.');
    expect(request.input).toEqual([{ role: 'user', content: 'Weather in Paris?' }]);
    const { messages, tools, toolChoice } = REQUEST;
    expect(buildOpenAIRequest('gpt-6-luna', { messages, tools, toolChoice, notice: 'No more tools.' }).instructions).toBe('No more tools.');
  });

  it('gives the text of a refusal as the reason, without the key', async () => {
    const delta = { type: 'response.refusal.delta', sequence_number: 0, item_id: 'm', output_index: 0, content_index: 0, delta: `I can't. ${KEY}` };
    const response = { id: 'r', object: 'response', status: 'completed', output: [], usage: null };
    const text = [delta, { type: 'response.completed', sequence_number: 1, response }]
      .map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`)
      .join('');
    const events = await collect(provider(new FakeFetch([{ kind: 'sse', text }])).stream(REQUEST));
    expect(lastOf(events, 'stop')).toMatchObject({ reason: 'refusal', detail: "the model declined this request: I can't. [REDACTED]" });
  });

  it('builds input from messages that have no native items', () => {
    const assistant: AssistantMessage = {
      role: 'assistant',
      content: 'Checking.',
      toolCalls: [{ id: 'c1', name: 'mcp__x__y', argumentsJson: '{}' }],
    };
    expect(toOpenAIInput([assistant])).toEqual([
      { role: 'assistant', content: 'Checking.' },
      { type: 'function_call', call_id: 'c1', name: 'mcp__x__y', arguments: '{}' },
    ]);
  });

  it('sends a cut-off call back with empty arguments, and keeps the original in the messages', async () => {
    const broken = '{"text":"a very long no';
    const spaced = '{ "text": "a",  "n": 1.0 }';
    const reasoning = { id: 'rs_1', type: 'reasoning', summary: [], encrypted_content: 'blob' };
    const item = (id: string, args: string) => ({
      id: `fc_${id}`, type: 'function_call', call_id: id, name: NOTE_TOOL.name, arguments: args, status: 'incomplete',
    });
    const output = [reasoning, item('c1', spaced), item('c2', broken)];
    const response = {
      id: 'resp_1', object: 'response', status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' }, output, usage: null,
    };
    const text = `event: response.incomplete\ndata: ${JSON.stringify({ type: 'response.incomplete', sequence_number: 0, response })}\n\n`;
    const fetch = new FakeFetch([{ kind: 'sse', text }, sse('openai/text.sse')]);
    const events = await collect(
      runAgent({
        provider: provider(fetch),
        executor: { tools: [NOTE_TOOL], call: () => Promise.reject(new Error('must not run')) },
        approver: () => Promise.resolve(true),
        prompt: 'x',
      }),
    );
    const input = fetch.requests[1]?.body['input'] as Record<string, unknown>[];
    // Everything but the broken arguments goes back exactly as it came.
    expect(input.slice(1, 4)).toEqual([reasoning, item('c1', spaced), item('c2', '{}')]);
    expect(input[5]?.['output']).toBe(
      'Error: the arguments were cut off by the output token limit. Send a shorter call. ' +
        'What you sent ended with "{\\"text\\":\\"a very long no". This history shows the call with empty arguments.',
    );
    const stored = lastOf(events, 'turn_end').messages[1] as AssistantMessage;
    expect(stored.toolCalls.map((call) => call.argumentsJson)).toEqual([spaced, broken]);
    expect(stored.native?.items).toEqual(output);
  });

  it.each([
    ['{"text":"cut', '{}'],
    ['[1]', '{}'],
    ['', '{}'],
    ['{ "n": 1.0,\n"big": 12345678901234567890 }', '{ "n": 1.0,\n"big": 12345678901234567890 }'],
  ])('builds a call without native items from the arguments %j', (argumentsJson, sent) => {
    const message: AssistantMessage = { role: 'assistant', content: '', toolCalls: [{ id: 'c1', name: 'x', argumentsJson }] };
    expect(toOpenAIInput([message])).toEqual([{ type: 'function_call', call_id: 'c1', name: 'x', arguments: sent }]);
  });
});
