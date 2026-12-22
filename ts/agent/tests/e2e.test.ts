// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * End to end: recorded-style provider streams, the real SDKs, the real agent loop and a
 * real MCP server (in memory and as a stdio subprocess). Only the network is replaced.
 */
import { describe, expect, it } from 'vitest';
import { createApprovalPolicy } from '../src/approval.ts';
import { runAgent, wrapUntrusted } from '../src/loop.ts';
import { createProvider } from '../src/providers/index.ts';
import type { ProviderName } from '../src/types.ts';
import { ScriptedProvider, collect, lastOf, ofType, textResponse, toolResponse } from './helpers/collect.ts';
import { FakeFetch, sse } from './helpers/fake-fetch.ts';
import { runCli } from './helpers/io.ts';
import { STDIO_SERVER, inMemoryToolbox } from './helpers/mcp.ts';

const WEATHER = 'mcp__lmchat-test__get_weather';

interface Case {
  readonly provider: ProviderName;
  readonly toolFixture: string;
  readonly callId: string;
  readonly answer: string;
  readonly env: Record<string, string>;
}

const CASES: readonly Case[] = [
  {
    provider: 'openai',
    toolFixture: 'openai/tool-call.sse',
    callId: 'call_weather_1',
    answer: 'Hello from OpenAI.',
    env: { OPENAI_API_KEY: 'test-key' },
  },
  {
    provider: 'anthropic',
    toolFixture: 'anthropic/tool-use.sse',
    callId: 'toolu_01',
    answer: 'Hello from Claude.',
    env: { ANTHROPIC_API_KEY: 'test-key' },
  },
  {
    provider: 'gemini',
    toolFixture: 'gemini/function-call.sse',
    callId: 'fc-gem-1',
    answer: 'Hello from Gemini.',
    env: { GEMINI_API_KEY: 'test-key' },
  },
];

describe.each(CASES)('$provider with an MCP server', ({ provider, toolFixture, callId, answer, env }) => {
  const toolResult = wrapUntrusted(WEATHER, callId, 'Paris: 18 °C, light rain.');

  it('streams, calls the tool, feeds the result back and answers (in memory)', async () => {
    const fetch = new FakeFetch([sse(toolFixture), sse(`${provider}/text.sse`)]);
    const toolbox = await inMemoryToolbox();
    try {
      const events = await collect(
        runAgent({
          provider: createProvider(provider, { apiKey: 'test-key', fetch: fetch.fetch, maxRetries: 0 }),
          executor: toolbox,
          approver: createApprovalPolicy({ approveAll: false }),
          prompt: 'Weather in Paris?',
        }),
      );
      expect(lastOf(events, 'tool_result')).toMatchObject({ name: WEATHER, outcome: 'ok', content: toolResult });
      const end = lastOf(events, 'turn_end');
      expect(end).toMatchObject({ reason: 'completed', rounds: 2 });
      expect(end.messages.at(-1)).toMatchObject({ role: 'assistant', content: answer });
      // The follow-up request carries the wrapped tool output.
      expect(JSON.stringify(fetch.requests[1]?.body)).toContain(JSON.stringify(toolResult).slice(1, -1));
      expect(fetch.pending).toBe(0);
    } finally {
      await toolbox.close();
    }
  });

  it('does the same through the CLI and a stdio subprocess', async () => {
    const fetch = new FakeFetch([sse(toolFixture), sse(`${provider}/text.sse`)]);
    const result = await runCli(
      ['-p', provider, '--mcp', `"${process.execPath}" "${STDIO_SERVER}"`, 'Weather in Paris?'],
      { env, createProvider: (name, options) => createProvider(name, { ...options, fetch: fetch.fetch }) },
    );
    expect(result.code).toBe(0);
    expect(result.stdout.endsWith(`${answer}\n`)).toBe(true);
    expect(result.stderr).toContain(`[tool] ${WEATHER} → ok`);
    expect(result.stderr).toContain('[completed · 2 round(s)');
  });
});

describe('approval and untrusted output against the MCP server', () => {
  it('denies a write tool and a tool without hints, and neutralizes an envelope escape', async () => {
    const toolbox = await inMemoryToolbox();
    try {
      const events = await collect(
        runAgent({
          provider: new ScriptedProvider([
            toolResponse([
              { name: 'mcp__lmchat-test__write_note', args: '{"text":"x"}' },
              { name: 'mcp__lmchat-test__note_count', args: '{}' },
              { name: 'mcp__lmchat-test__read_document', args: '' },
              { name: 'mcp__lmchat-test__big_output', args: '{}' },
            ]),
            textResponse('Done.'),
          ]),
          executor: toolbox,
          approver: createApprovalPolicy({ approveAll: false }),
          prompt: 'Go',
        }),
      );
      const results = ofType(events, 'tool_result');
      expect(results.map((event) => event.outcome)).toEqual(['denied', 'denied', 'ok', 'ok']);
      expect(results[2]?.content.match(/<\/untrusted-data>/g)).toHaveLength(1);
      expect(results[3]?.content).toContain('more characters truncated]');
    } finally {
      await toolbox.close();
    }
  });
});
