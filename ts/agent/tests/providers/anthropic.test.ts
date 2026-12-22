// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from 'vitest';
import { AnthropicProvider, toAnthropicMessages } from '../../src/providers/anthropic.ts';
import type { ChatRequest, StreamEvent } from '../../src/types.ts';
import { REQUEST, WEATHER_TOOL, collect, lastOf, ofType } from '../helpers/collect.ts';
import { FakeFetch, jsonReply, sse } from '../helpers/fake-fetch.ts';

const KEY = 'sk-ant-test-0000000000000000';

function provider(fetch: FakeFetch, maxRetries = 0): AnthropicProvider {
  return new AnthropicProvider({ apiKey: KEY, model: 'claude-haiku-5-5', fetch: fetch.fetch, maxRetries });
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
      inputTokens: 310,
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
});
