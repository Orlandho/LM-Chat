// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it, vi } from 'vitest';
import { GeminiProvider, SYNTHETIC_ID_PREFIX, toGeminiContents } from '../../src/providers/gemini.ts';
import type { ChatRequest, StreamEvent } from '../../src/types.ts';
import { REQUEST, collect, lastOf, ofType } from '../helpers/collect.ts';
import { FakeFetch, jsonReply, sse } from '../helpers/fake-fetch.ts';

const KEY = 'AIzaSyTEST-0000000000000000000000000';

function provider(fetch: FakeFetch, maxRetries = 0): GeminiProvider {
  return new GeminiProvider({ apiKey: KEY, model: 'gemini-3.5-flash-lite', fetch: fetch.fetch, maxRetries });
}

describe('GeminiProvider', () => {
  it('streams text and sends a streamGenerateContent request with function declarations', async () => {
    const fetch = new FakeFetch([sse('gemini/text.sse')]);
    const events = await collect(provider(fetch).stream(REQUEST));

    expect(ofType(events, 'text_delta').map((event) => event.text)).toEqual(['Hello', ' from Gemini.']);
    expect(lastOf(events, 'usage').usage).toEqual({ inputTokens: 18, outputTokens: 5, cachedInputTokens: 8 });
    expect(lastOf(events, 'stop')).toMatchObject({ reason: 'end_turn', message: { content: 'Hello from Gemini.' } });

    const [request] = fetch.requests;
    expect(request?.url).toContain('/models/gemini-3.5-flash-lite:streamGenerateContent?alt=sse');
    expect(request?.headers.get('x-goog-api-key')).toBe(KEY);
    expect(request?.body).toMatchObject({
      contents: [{ role: 'user', parts: [{ text: 'Weather in Paris?' }] }],
      systemInstruction: { parts: [{ text: 'Be brief.' }] },
      tools: [
        {
          functionDeclarations: [
            {
              name: 'mcp__lmchat-test__get_weather',
              parametersJsonSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
            },
          ],
        },
      ],
      toolConfig: { functionCallingConfig: { mode: 'AUTO' } },
    });
  });

  it('emits a function call and replays its thought signature exactly', async () => {
    const fetch = new FakeFetch([sse('gemini/function-call.sse', { chunkSize: 6 }), sse('gemini/text.sse')]);
    const events = await collect(provider(fetch).stream(REQUEST));
    expect(ofType(events, 'tool_call_start')).toEqual([
      { type: 'tool_call_start', index: 0, id: 'fc-gem-1', name: 'mcp__lmchat-test__get_weather' },
    ]);
    const stop = lastOf(events, 'stop');
    expect(stop.reason).toBe('tool_use');
    expect(stop.message.toolCalls).toEqual([
      { id: 'fc-gem-1', name: 'mcp__lmchat-test__get_weather', argumentsJson: '{"city":"Paris"}' },
    ]);
    expect(lastOf(events, 'usage').usage).toEqual({ inputTokens: 140, outputTokens: 50, reasoningTokens: 38 });

    const followUp: ChatRequest = {
      ...REQUEST,
      toolChoice: 'none',
      notice: 'No more tools.',
      messages: [
        ...REQUEST.messages,
        stop.message,
        { role: 'tool', callId: 'fc-gem-1', name: 'mcp__lmchat-test__get_weather', content: 'Rain', isError: false },
      ],
    };
    await collect(provider(fetch).stream(followUp));
    const body = fetch.requests[1]?.body;
    expect(body?.['toolConfig']).toEqual({ functionCallingConfig: { mode: 'NONE' } });
    // The notice goes with the system instruction of this request, not next to the results.
    expect(body?.['systemInstruction']).toMatchObject({ parts: [{ text: 'Be brief.\n\nNo more tools.' }] });
    expect(body?.['contents']).toEqual([
      { role: 'user', parts: [{ text: 'Weather in Paris?' }] },
      {
        role: 'model',
        parts: [
          {
            functionCall: { id: 'fc-gem-1', name: 'mcp__lmchat-test__get_weather', args: { city: 'Paris' } },
            thoughtSignature: 'CiQB0e2Kb-signature-gem-1',
          },
        ],
      },
      {
        role: 'user',
        parts: [{ functionResponse: { id: 'fc-gem-1', name: 'mcp__lmchat-test__get_weather', response: { output: 'Rain' } } }],
      },
    ]);
  });

  it('handles parallel calls without ids: made-up ids never reach the API', async () => {
    const fetch = new FakeFetch([sse('gemini/parallel-function-calls.sse')]);
    const events = await collect(provider(fetch).stream(REQUEST));
    const stop = lastOf(events, 'stop');
    expect(stop.message.content).toBe('Checking both.');
    expect(stop.message.toolCalls.map((call) => call.name)).toEqual([
      'mcp__lmchat-test__get_weather',
      'mcp__lmchat-test__add',
    ]);
    for (const call of stop.message.toolCalls) expect(call.id.startsWith(SYNTHETIC_ID_PREFIX)).toBe(true);
    const [weather, add] = stop.message.toolCalls;
    const contents = toGeminiContents([
      stop.message,
      { role: 'tool', callId: weather?.id ?? '', name: weather?.name ?? '', content: 'Clear', isError: false },
      { role: 'tool', callId: add?.id ?? '', name: add?.name ?? '', content: 'Denied', isError: true },
    ]);
    expect(contents[0]?.parts?.map((part) => part.thoughtSignature)).toEqual(['CiQB-sig-text', 'CiQB-sig-call', undefined]);
    expect(contents[1]).toEqual({
      role: 'user',
      parts: [
        { functionResponse: { name: 'mcp__lmchat-test__get_weather', response: { output: 'Clear' } } },
        { functionResponse: { name: 'mcp__lmchat-test__add', response: { error: 'Denied' } } },
      ],
    });
  });

  it('maps SAFETY and MAX_TOKENS finish reasons', async () => {
    const safety = await collect(provider(new FakeFetch([sse('gemini/safety.sse')])).stream(REQUEST));
    expect(lastOf(safety, 'stop').reason).toBe('content_filter');
    const max = await collect(provider(new FakeFetch([sse('gemini/max-tokens.sse')])).stream(REQUEST));
    expect(lastOf(max, 'stop').reason).toBe('max_tokens');
  });

  it('reports a stream that is cut off, or empty, as a protocol error', async () => {
    const partial = 'data: {"candidates": [{"content": {"parts": [{"text": "Hel"}],"role": "model"},"index": 0}]}\n\n';
    const call =
      'data: {"candidates": [{"content": {"parts": [{"functionCall": {"name": "f","args": {}}}],"role": "model"},"index": 0}]}\n\n';
    for (const text of [partial, call, '']) {
      const events = await collect(provider(new FakeFetch([{ kind: 'sse', text }])).stream(REQUEST));
      expect(events.at(-1), text).toMatchObject({ type: 'error', error: { kind: 'protocol' } });
      expect(ofType(events, 'stop')).toHaveLength(0);
    }
  });

  it('treats a response the model got wrong as an error that names the reason', async () => {
    for (const reason of ['MALFORMED_FUNCTION_CALL', 'UNEXPECTED_TOOL_CALL', 'MALFORMED_RESPONSE']) {
      const text = `data: {"candidates": [{"content": {},"finishReason": "${reason}","index": 0}],"usageMetadata": {"promptTokenCount": 9}}\n\n`;
      const events = await collect(provider(new FakeFetch([{ kind: 'sse', text }])).stream(REQUEST));
      expect(events.map((event) => event.type)).toEqual(['usage', 'error']);
      expect(lastOf(events, 'error').error).toMatchObject({ kind: 'protocol', message: expect.stringContaining(reason) as string });
    }
  });

  it('reports a blocked prompt as a filter stop, not as a cut-off stream', async () => {
    const text = 'data: {"promptFeedback": {"blockReason": "SAFETY"},"usageMetadata": {"promptTokenCount": 9}}\n\n';
    const events = await collect(provider(new FakeFetch([{ kind: 'sse', text }])).stream(REQUEST));
    expect(lastOf(events, 'stop').reason).toBe('content_filter');
  });

  it('ignores the Vertex AI switch and the SDK warning about two keys', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    vi.stubEnv('GOOGLE_API_KEY', 'other-key-from-env');
    vi.stubEnv('GEMINI_API_KEY', KEY);
    vi.stubEnv('GOOGLE_GENAI_USE_VERTEXAI', 'true');
    try {
      const fetch = new FakeFetch([sse('gemini/text.sse')]);
      await collect(provider(fetch).stream(REQUEST));
      expect(fetch.requests[0]?.url).toContain('https://generativelanguage.googleapis.com/');
      expect(fetch.requests[0]?.headers.get('x-goog-api-key')).toBe(KEY);
      expect(warn).not.toHaveBeenCalled();
      console.warn('still works');
      expect(warn).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllEnvs();
      warn.mockRestore();
    }
  });

  it('reports an error chunk inside the stream', async () => {
    const events = await collect(provider(new FakeFetch([sse('gemini/error-chunk.sse')])).stream(REQUEST));
    expect(events[0]).toEqual({ type: 'text_delta', text: 'Partial' });
    expect(lastOf(events, 'error').error).toMatchObject({ kind: 'overloaded', status: 503 });
  });

  it('maps a 429 to rate_limit without retrying when retries are off', async () => {
    const fetch = new FakeFetch([
      jsonReply(429, { error: { code: 429, message: 'Resource exhausted.', status: 'RESOURCE_EXHAUSTED' } }),
    ]);
    const events = await collect(provider(fetch).stream(REQUEST));
    expect(lastOf(events, 'error').error).toMatchObject({ kind: 'rate_limit', status: 429 });
    expect(fetch.requests).toHaveLength(1);
  });

  it('ends with an aborted error when the signal fires mid-stream', async () => {
    const controller = new AbortController();
    const first = 'data: {"candidates": [{"content": {"parts": [{"text": "Hel"}],"role": "model"},"index": 0}]}\n\n';
    const fetch = new FakeFetch([{ kind: 'sse', text: first, hang: true }]);
    const events: StreamEvent[] = [];
    for await (const event of provider(fetch).stream(REQUEST, controller.signal)) {
      events.push(event);
      if (event.type === 'text_delta') controller.abort();
    }
    expect(events.at(-1)).toMatchObject({ type: 'error', error: { kind: 'aborted' } });
  });

  it('builds model turns for messages without native parts and skips empty ones', () => {
    expect(
      toGeminiContents([
        { role: 'assistant', content: '', toolCalls: [] },
        {
          role: 'assistant',
          content: 'Calling.',
          toolCalls: [
            { id: 'real-id', name: 'f', argumentsJson: '{"x":1}' },
            { id: `${SYNTHETIC_ID_PREFIX}1`, name: 'g', argumentsJson: '[1]' },
          ],
        },
      ]),
    ).toEqual([
      {
        role: 'model',
        parts: [
          { text: 'Calling.' },
          { functionCall: { id: 'real-id', name: 'f', args: { x: 1 } } },
          { functionCall: { name: 'g', args: {} } },
        ],
      },
    ]);
  });
});
