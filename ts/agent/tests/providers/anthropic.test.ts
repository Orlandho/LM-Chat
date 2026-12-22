// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from 'vitest';
import { AnthropicProvider, buildAnthropicRequest, toAnthropicMessages } from '../../src/providers/anthropic.ts';
import { FINAL_NOTICES, runAgent, type AgentEvent, type ToolExecutor } from '../../src/loop.ts';
import type { ChatRequest, StreamEvent } from '../../src/types.ts';
import { NOTE_TOOL, REQUEST, WEATHER_TOOL, collect, lastOf, ofType } from '../helpers/collect.ts';
import { FakeFetch, jsonReply, sse, type Reply } from '../helpers/fake-fetch.ts';

const KEY = 'sk-ant-test-0000000000000000';

function provider(fetch: FakeFetch, maxRetries = 0): AnthropicProvider {
  return new AnthropicProvider({ apiKey: KEY, model: 'claude-haiku-5-5', fetch: fetch.fetch, maxRetries });
}

/** A stream in the documented format: a signed thinking block, a call or text, then the stop. */
function reply(options: {
  stop: unknown;
  call?: boolean;
  text?: string;
  start?: Record<string, unknown>;
  usage?: Record<string, unknown> | null;
}): Reply {
  const { stop, call = false, text, start = {}, usage = { output_tokens: 40 } } = options;
  const signature = `sig-${String(stop)}`;
  const event = (type: string, data: object): string => `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`;
  const block = (index: number, content_block: object, delta: object): string =>
    event('content_block_start', { index, content_block }) +
    event('content_block_delta', { index, delta }) +
    event('content_block_stop', { index });
  const message = {
    id: 'msg_1', type: 'message', role: 'assistant', model: 'claude-sonnet-5-6', content: [], stop_reason: null, stop_sequence: null,
    usage: { input_tokens: 100, cache_creation_input_tokens: 0, cache_read_input_tokens: 0, output_tokens: 1, ...start },
  };
  const delta = typeof stop === 'object' && stop !== null ? stop : { stop_reason: stop, stop_sequence: null, stop_details: null };
  return {
    kind: 'sse',
    text:
      event('message_start', { message }) +
      event('ping', {}) +
      block(0, { type: 'thinking', thinking: '', signature: '' }, { type: 'signature_delta', signature }) +
      (text === undefined ? '' : block(1, { type: 'text', text: '' }, { type: 'text_delta', text })) +
      (call
        ? block(2, { type: 'tool_use', id: 'toolu_1', name: NOTE_TOOL.name, input: {} }, { type: 'input_json_delta', partial_json: '{"text":"a"}' })
        : '') +
      event('message_delta', { delta, ...(usage === null ? {} : { usage }) }) +
      event('message_stop', {}),
  };
}

async function runTurn(replies: Reply[], maxToolRounds = 8) {
  const fetch = new FakeFetch(replies);
  const calls: string[] = [];
  const executor: ToolExecutor = {
    tools: [WEATHER_TOOL, NOTE_TOOL],
    call: (name) => {
      calls.push(name);
      return Promise.resolve({ text: 'saved', isError: false });
    },
  };
  const events: AgentEvent[] = await collect(
    runAgent({ provider: provider(fetch), executor, approver: () => Promise.resolve(true), prompt: 'x', budgets: { maxToolRounds } }),
  );
  return { calls, bodies: fetch.requests.map((request) => request.body), end: lastOf(events, 'turn_end') };
}

describe('AnthropicProvider', () => {
  it('streams text and sends tools with eager input streaming, without sampling parameters', async () => {
    const fetch = new FakeFetch([sse('anthropic/text.sse')]);
    const events = await collect(provider(fetch).stream(REQUEST));

    expect(ofType(events, 'text_delta').map((event) => event.text).join('')).toBe('Hello from Claude.');
    expect(lastOf(events, 'usage').usage).toEqual({ inputTokens: 25, outputTokens: 12 });
    expect(lastOf(events, 'stop')).toMatchObject({ reason: 'end_turn', message: { content: 'Hello from Claude.' } });

    const [request] = fetch.requests;
    expect(request?.url).toBe('https://api.anthropic.com/v1/messages');
    // @anthropic-ai/sdk 1.x sends the API key as a bearer token.
    expect(request?.headers.get('authorization')).toBe(`Bearer ${KEY}`);
    expect(request?.headers.get('anthropic-version')).toBe('2026-10-21');
    expect(request?.body).toMatchObject({
      model: 'claude-haiku-5-5',
      max_tokens: 32_000,
      stream: true,
      system: 'Be brief.',
      tool_choice: { type: 'auto' },
      messages: [{ role: 'user', content: 'Weather in Paris?' }],
      tools: [
        {
          name: 'mcp__lmchat-test__get_weather',
          eager_input_streaming: true,
          input_schema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
        },
      ],
    });
    expect(request?.body).not.toHaveProperty('temperature');
    expect(request?.body).not.toHaveProperty('thinking');
  });

  it('accumulates input_json_delta across chunks and keeps the signed thinking block', async () => {
    const fetch = new FakeFetch([sse('anthropic/tool-use.sse', { chunkSize: 4 })]);
    const events = await collect(provider(fetch).stream(REQUEST));

    expect(ofType(events, 'tool_call_delta').map((event) => event.argumentsDelta).join('')).toBe('{"city": "Paris"}');
    const stop = lastOf(events, 'stop');
    expect(stop.reason).toBe('tool_use');
    expect(stop.message.content).toBe('Let me check.');
    expect(stop.message.toolCalls).toEqual([
      { id: 'toolu_01', name: 'mcp__lmchat-test__get_weather', argumentsJson: '{"city": "Paris"}' },
    ]);
    expect(lastOf(events, 'usage').usage).toEqual({
      // 310 uncached and 200 read from the cache.
      inputTokens: 510,
      outputTokens: 48,
      cachedInputTokens: 200,
      reasoningTokens: 20,
    });
    expect(stop.message.native?.items).toEqual([
      { type: 'thinking', thinking: '', signature: 'EqQBCkgIARABGAIiQ-signature-1' },
      { type: 'text', text: 'Let me check.' },
      { type: 'tool_use', id: 'toolu_01', name: 'mcp__lmchat-test__get_weather', input: { city: 'Paris' } },
    ]);
  });

  it('handles parallel tool_use blocks, a call without arguments and redacted thinking', async () => {
    const fetch = new FakeFetch([sse('anthropic/parallel-tool-use.sse')]);
    const events = await collect(provider(fetch).stream(REQUEST));
    const stop = lastOf(events, 'stop');
    expect(stop.message.toolCalls).toEqual([
      { id: 'toolu_a', name: 'mcp__lmchat-test__get_weather', argumentsJson: '{"city": "Oslo"}' },
      { id: 'toolu_b', name: 'mcp__lmchat-test__list_cities', argumentsJson: '{}' },
    ]);
    expect(stop.message.native?.items[0]).toEqual({ type: 'redacted_thinking', data: 'EmwKAhgBEgy-redacted-1' });
  });

  it('sends parallel tool results back in one user message after the replayed assistant turn', async () => {
    const fetch = new FakeFetch([sse('anthropic/parallel-tool-use.sse'), sse('anthropic/text.sse')]);
    const first = lastOf(await collect(provider(fetch).stream(REQUEST)), 'stop').message;
    const followUp: ChatRequest = {
      ...REQUEST,
      toolChoice: 'none',
      messages: [
        ...REQUEST.messages,
        first,
        { role: 'tool', callId: 'toolu_a', name: 'mcp__lmchat-test__get_weather', content: 'Clear', isError: false },
        { role: 'tool', callId: 'toolu_b', name: 'mcp__lmchat-test__list_cities', content: 'Denied', isError: true },
      ],
    };
    await collect(provider(fetch).stream(followUp));
    const body = fetch.requests[1]?.body;
    expect(body?.['tool_choice']).toEqual({ type: 'none' });
    expect(body?.['messages']).toEqual([
      { role: 'user', content: 'Weather in Paris?' },
      { role: 'assistant', content: first.native?.items },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'toolu_a', content: 'Clear' },
          { type: 'tool_result', tool_use_id: 'toolu_b', content: 'Denied', is_error: true },
        ],
      },
    ]);
  });

  it('maps refusal and max_tokens stop reasons', async () => {
    const refusal = await collect(provider(new FakeFetch([sse('anthropic/refusal.sse')])).stream(REQUEST));
    expect(lastOf(refusal, 'stop').reason).toBe('refusal');
    const cut = await collect(provider(new FakeFetch([sse('anthropic/max-tokens-tool.sse')])).stream(REQUEST));
    const stop = lastOf(cut, 'stop');
    expect(stop.reason).toBe('max_tokens');
    expect(stop.message.toolCalls[0]?.argumentsJson).toBe('{"text": "a very long no');
    // The cut-off input is replayed as an empty object, which the API accepts.
    expect(stop.message.native?.items[0]).toMatchObject({ type: 'tool_use', input: {} });
  });

  it('reports an in-stream overloaded_error', async () => {
    const events = await collect(provider(new FakeFetch([sse('anthropic/overloaded.sse')])).stream(REQUEST));
    expect(lastOf(events, 'error').error.kind).toBe('overloaded');
    expect(events.map((event) => event.type)).toEqual(['usage', 'error']);
    expect(lastOf(events, 'usage').usage).toEqual({ inputTokens: 25, outputTokens: 1, partial: true });
  });

  it.each([
    ['after message_start', 'event: content_block_start', { inputTokens: 510, outputTokens: 3, cachedInputTokens: 200 }],
    ['before message_stop', 'event: message_stop', { inputTokens: 510, outputTokens: 48, cachedInputTokens: 200, reasoningTokens: 20 }],
  ])('reports the known counts as partial when the stream is cut off %s', async (_, end, usage) => {
    const reply = sse('anthropic/tool-use.sse');
    const text = reply.kind === 'sse' ? (reply.text.split(end)[0] ?? '') : '';
    const events = await collect(provider(new FakeFetch([{ kind: 'sse', text }])).stream(REQUEST));
    expect(events.slice(-2).map((event) => event.type)).toEqual(['usage', 'error']);
    expect(ofType(events, 'usage')).toEqual([{ type: 'usage', usage: { ...usage, partial: true } }]);
    expect(lastOf(events, 'error').error.kind).toBe('protocol');
  });

  it('reports no counts when the stream ends before message_start', async () => {
    const events = await collect(provider(new FakeFetch([{ kind: 'sse', text: 'event: ping\ndata: {"type":"ping"}\n\n' }])).stream(REQUEST));
    expect(events.map((event) => event.type)).toEqual(['error']);
  });

  it('maps a 429 to rate_limit with retry-after', async () => {
    const fetch = new FakeFetch([
      jsonReply(429, { type: 'error', error: { type: 'rate_limit_error', message: 'Rate limited' } }, { 'retry-after': '3' }),
    ]);
    const events = await collect(provider(fetch).stream(REQUEST));
    expect(lastOf(events, 'error').error).toMatchObject({ kind: 'rate_limit', status: 429, retryAfterSeconds: 3 });
  });

  it('maps a 529 to overloaded', async () => {
    const fetch = new FakeFetch([jsonReply(529, { type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } })]);
    const events = await collect(provider(fetch).stream(REQUEST));
    expect(lastOf(events, 'error').error).toMatchObject({ kind: 'overloaded', status: 529 });
  });

  it('ends with an aborted error when the signal fires mid-stream', async () => {
    const controller = new AbortController();
    const text = sse('anthropic/text.sse');
    const partial = text.kind === 'sse' ? text.text.split('event: content_block_stop')[0] ?? '' : '';
    const fetch = new FakeFetch([{ kind: 'sse', text: partial, hang: true }]);
    const events: StreamEvent[] = [];
    for await (const event of provider(fetch).stream(REQUEST, controller.signal)) {
      events.push(event);
      if (event.type === 'text_delta') controller.abort();
    }
    expect(events.at(-1)).toEqual({ type: 'error', error: { kind: 'aborted', message: 'The request was aborted.' } });
    expect(ofType(events, 'usage').map((event) => event.usage.partial)).toEqual([true]);
  });

  it('skips an assistant turn with no content and builds blocks for turns without native items', () => {
    expect(
      toAnthropicMessages([
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: '', toolCalls: [] },
        { role: 'assistant', content: 'Calling.', toolCalls: [{ id: 't1', name: WEATHER_TOOL.name, argumentsJson: 'not json' }] },
      ]),
    ).toEqual([
      { role: 'user', content: 'Hi' },
      {
        role: 'assistant',
        content: [
          { type: 'text', text: 'Calling.' },
          { type: 'tool_use', id: 't1', name: WEATHER_TOOL.name, input: {} },
        ],
      },
    ]);
  });

  it('counts cache reads and writes in the input, and takes the last cumulative counts', async () => {
    const usageOf = async (options: Parameters<typeof reply>[0]) =>
      lastOf(await collect(provider(new FakeFetch([reply(options)])).stream(REQUEST)), 'usage').usage;
    const start = { input_tokens: 50, cache_creation_input_tokens: 1200, cache_read_input_tokens: 3000 };
    expect(await usageOf({ stop: 'end_turn', text: 'Hi', start })).toEqual({
      inputTokens: 4250,
      outputTokens: 40,
      cachedInputTokens: 3000,
      cacheWriteInputTokens: 1200,
    });
    const usage = { input_tokens: 60, cache_creation_input_tokens: null, cache_read_input_tokens: 3100, output_tokens: 7 };
    expect(await usageOf({ stop: 'end_turn', text: 'Hi', start, usage })).toEqual({
      inputTokens: 4360,
      outputTokens: 7,
      cachedInputTokens: 3100,
      cacheWriteInputTokens: 1200,
    });
  });

  it('survives a message_delta without usage and marks the count as partial', async () => {
    const { end } = await runTurn([reply({ stop: 'end_turn', text: 'Hi', usage: null })]);
    expect(end).toMatchObject({ reason: 'completed', usage: { inputTokens: 100, outputTokens: 1, partial: true } });
    expect(end.messages.at(-1)).toMatchObject({ content: 'Hi' });
  });

  it('shows the category and explanation of a refusal, and drops its partial output and calls', async () => {
    const cases: [object | null, string][] = [
      [{ type: 'refusal', category: 'cyber', explanation: `Not allowed. ${KEY}` }, 'the model declined this request (cyber): Not allowed. [REDACTED]'],
      [{ type: 'refusal', category: 'a_new_one', explanation: null }, 'the model declined this request (a_new_one)'],
      [{ type: 'refusal', category: null, explanation: null }, 'the model declined this request'],
      [null, 'the model declined this request'],
    ];
    for (const [stop_details, stopDetail] of cases) {
      const { calls, end } = await runTurn([reply({ stop: { stop_reason: 'refusal', stop_details }, text: 'Partial', call: true })]);
      expect(end).toMatchObject({ reason: 'refusal', stopReason: 'refusal', stopDetail });
      expect(end.messages).toEqual([]);
      expect(calls).toEqual([]);
    }
  });

  it.each([
    ['schema_enforcement_failed', 'protocol', 'never matched a tool or output schema (schema_enforcement_failed)'],
    ['pause_turn', 'protocol', "stopped with stop reason 'pause_turn' after requesting tools; no call was run"],
    ['brand_new_reason', 'protocol', "stopped with stop reason 'brand_new_reason' after requesting tools"],
    [null, 'protocol', 'stopped with no stop reason after requesting tools'],
    ['model_context_window_exceeded', 'bad_request', "filled the model's context window inside a tool call"],
  ] as const)('never runs the calls of a response that stopped with %s', async (stop, kind, message) => {
    const { calls, end } = await runTurn([reply({ stop, call: true })]);
    expect(end.reason).toBe('provider_error');
    expect(end.error?.kind).toBe(kind);
    expect(end.error?.message).toContain(message);
    // It was billed, so it is counted.
    expect(end.usage).toEqual({ inputTokens: 100, outputTokens: 40 });
    expect(calls).toEqual([]);
  });

  it.each([
    ['pause_turn', 'other', 'the provider paused the turn before it was finished (pause_turn)'],
    ['brand_new_reason', 'other', "the answer may be incomplete: the model stopped with stop reason 'brand_new_reason'"],
    ['model_context_window_exceeded', 'max_tokens', "the answer was cut off because it filled the model's context window"],
  ] as const)('keeps the text of a response that stopped with %s and says why', async (stop, stopReason, stopDetail) => {
    const { end } = await runTurn([reply({ stop, text: 'Part' })]);
    expect(end).toMatchObject({ reason: 'completed', stopReason, stopDetail });
    expect(end.messages.at(-1)).toMatchObject({ content: 'Part' });
  });

  it('keeps tools, system and signed thinking on the last request, and only forbids calls', async () => {
    const { bodies, calls, end } = await runTurn([reply({ stop: 'tool_use', call: true }), reply({ stop: 'end_turn', text: 'Done' })], 1);
    expect(end.reason).toBe('tool_budget_exhausted');
    expect(calls).toEqual([NOTE_TOOL.name]);
    const [first, last] = bodies;
    expect(first?.['tool_choice']).toEqual({ type: 'auto' });
    expect(last?.['tool_choice']).toEqual({ type: 'none' });
    for (const key of ['tools', 'system', 'model', 'max_tokens']) expect(last?.[key]).toEqual(first?.[key]);
    const messages = last?.['messages'] as { role: string; content: unknown }[];
    expect(messages[0]).toEqual((first?.['messages'] as unknown[])[0]);
    expect(messages[1]).toEqual({
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: '', signature: 'sig-tool_use' },
        { type: 'tool_use', id: 'toolu_1', name: NOTE_TOOL.name, input: { text: 'a' } },
      ],
    });
    // The notice is a system message of its own, after the message with the tool results.
    expect(messages).toHaveLength(4);
    expect(messages[2]).toMatchObject({ role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1' }] });
    expect(messages[3]).toEqual({ role: 'system', content: FINAL_NOTICES.tool_budget_exhausted });
    // Without its signed thinking, which would not be valid in a history without the notice.
    expect(end.messages.at(-1)).toEqual({ role: 'assistant', content: 'Done', toolCalls: [] });
  });

  it.each([
    ['claude-haiku-5-5', true],
    ['claude-sonnet-5-6', true],
    ['claude-opus-5-6', true],
    ['claude-opus-5', true],
    ['claude-opus-4-8', true],
    ['claude-sonnet-5', false],
    ['claude-opus-4-7', false],
    ['some/local-model', false],
  ])('sends the notice to %s as a system message: %s', (model, system) => {
    const result = { type: 'tool_result', tool_use_id: 't1', content: 'Rain' };
    const request: ChatRequest = {
      ...REQUEST,
      messages: [...REQUEST.messages, { role: 'tool', callId: 't1', name: WEATHER_TOOL.name, content: 'Rain', isError: false }],
      notice: 'No more tools.',
    };
    expect(buildAnthropicRequest(model, request).messages.slice(1)).toEqual(
      system
        ? [{ role: 'user', content: [result] }, { role: 'system', content: 'No more tools.' }]
        : [{ role: 'user', content: [result, { type: 'text', text: 'No more tools.' }] }],
    );
  });

  it('keeps the notice valid after a text prompt, and after an assistant turn', () => {
    const notice = 'No more tools.';
    expect(buildAnthropicRequest('local', { ...REQUEST, notice }).messages).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'Weather in Paris?' }, { type: 'text', text: notice }] },
    ]);
    const messages: ChatRequest['messages'] = [...REQUEST.messages, { role: 'assistant', content: 'Rain.', toolCalls: [] }];
    // A system message is rejected there.
    expect(buildAnthropicRequest('claude-opus-5-6', { ...REQUEST, messages, notice }).messages.at(-1)).toEqual({ role: 'user', content: notice });
  });
});
