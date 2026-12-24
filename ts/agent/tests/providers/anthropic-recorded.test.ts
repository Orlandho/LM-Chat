// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Replays the real Claude streams that LM-Chat's evaluation recorded (`evals/cassettes/anthropic`)
 * through this adapter. The files in `tests/fixtures/` are written by hand from the API's
 * documentation; these are what the API sent.
 *
 * No expected value comes from this adapter. The text, the stop reason and the token counts are
 * read from the raw events. Each assistant turn that was sent back is also compared with the one
 * that LM-Chat's Python adapter built from the same stream, which is in the next recorded request.
 */
import { readFileSync, readdirSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AnthropicProvider } from '../../src/providers/anthropic.ts';
import { REQUEST, collect, lastOf, ofType } from '../helpers/collect.ts';
import { FakeFetch } from '../helpers/fake-fetch.ts';

const RECORDINGS = new URL('../../../../evals/cassettes/anthropic/', import.meta.url);

interface Block {
  readonly type: string;
}

interface Interaction {
  readonly request: { readonly messages: readonly { readonly role: string; readonly content: string | readonly Block[] }[] };
  readonly chunks: readonly string[];
}

interface RawUsage {
  readonly input_tokens?: number;
  readonly cache_read_input_tokens?: number;
  readonly cache_creation_input_tokens?: number;
  readonly output_tokens?: number;
  readonly output_tokens_details?: { readonly thinking_tokens?: number };
}

/** The parts of the raw events that the tests read. */
interface RawEvent {
  readonly type: string;
  readonly message?: { readonly usage: RawUsage };
  readonly content_block?: { readonly type: string };
  readonly delta?: { readonly type?: string; readonly text?: string; readonly stop_reason?: string };
  readonly usage?: RawUsage;
}

interface Recording {
  readonly name: string;
  readonly model: string;
  readonly interactions: readonly Interaction[];
}

const recordings: Recording[] = readdirSync(RECORDINGS, { recursive: true, encoding: 'utf8' })
  .filter((path) => path.endsWith('.json'))
  .map((path) => path.replaceAll('\\', '/'))
  .sort()
  .map((path) => {
    const { model, interactions } = JSON.parse(readFileSync(new URL(path, RECORDINGS), 'utf8')) as Omit<Recording, 'name'>;
    // A request that failed is recorded too, before the one that was sent again.
    const answered = interactions.filter((item) => rawEvents(item).some((event) => event.type === 'message_stop'));
    return { name: path.replace(/\.json$/, ''), model, interactions: answered };
  });

function rawEvents(interaction: Interaction): RawEvent[] {
  return interaction.chunks
    .join('')
    .split('\n')
    .filter((line) => line.startsWith('data: '))
    .map((line) => JSON.parse(line.slice('data: '.length)) as RawEvent);
}

function blockTypes(interaction: Interaction): string[] {
  return rawEvents(interaction).flatMap((event) => (event.content_block === undefined ? [] : [event.content_block.type]));
}

/** The assistant turn that the Python adapter sent back after interaction `index`, if the chat went on. */
function replayedTurn(recording: Recording, index: number): Block[] | undefined {
  const sent = recording.interactions[index]?.request.messages.length ?? 0;
  const turn = recording.interactions[index + 1]?.request.messages[sent];
  if (turn?.role !== 'assistant' || typeof turn.content === 'string') return undefined;
  return [...turn.content];
}

describe('AnthropicProvider with recorded Claude streams', () => {
  it('has recordings of text, thinking, parallel calls and turns that were sent back', () => {
    const interactions = recordings.flatMap((recording) => recording.interactions);
    expect(new Set(interactions.flatMap(blockTypes))).toEqual(new Set(['text', 'thinking', 'tool_use']));
    expect(interactions.some((item) => blockTypes(item).filter((type) => type === 'tool_use').length > 1)).toBe(true);
    expect(recordings.some((recording) => recording.interactions.some((_, index) => replayedTurn(recording, index) !== undefined))).toBe(true);
  });

  it.each(recordings)('$name', async (recording) => {
    for (const [index, interaction] of recording.interactions.entries()) {
      const fetch = new FakeFetch([{ kind: 'sse', text: interaction.chunks.join(''), chunkSize: 100 }]);
      const provider = new AnthropicProvider({ apiKey: 'sk-ant-test-0000000000000000', model: recording.model, fetch: fetch.fetch, maxRetries: 0 });
      const events = await collect(provider.stream(REQUEST));
      const raw = rawEvents(interaction);

      expect(ofType(events, 'error')).toEqual([]);
      const stop = lastOf(events, 'stop');
      expect(stop.reason).toBe(raw.find((event) => event.type === 'message_delta')?.delta?.stop_reason);

      const text = raw.map((event) => (event.delta?.type === 'text_delta' ? (event.delta.text ?? '') : '')).join('');
      expect(stop.message.content).toBe(text);
      expect(ofType(events, 'text_delta').map((event) => event.text).join('')).toBe(text);

      // Each count is cumulative, and the last event that has it is right.
      const usage = raw.reduce<RawUsage>((last, event) => ({ ...last, ...(event.message?.usage ?? event.usage) }), {});
      const { cachedInputTokens = 0, cacheWriteInputTokens = 0, reasoningTokens = 0, ...counts } = lastOf(events, 'usage').usage;
      expect(cachedInputTokens).toBe(usage.cache_read_input_tokens);
      expect(cacheWriteInputTokens).toBe(usage.cache_creation_input_tokens);
      expect(reasoningTokens).toBe(usage.output_tokens_details?.thinking_tokens);
      expect(counts).toEqual({
        inputTokens: (usage.input_tokens ?? 0) + cachedInputTokens + cacheWriteInputTokens,
        outputTokens: usage.output_tokens,
      });

      const calls = stop.message.toolCalls.map(({ id, name, argumentsJson }) => ({
        type: 'tool_use', id, name, input: JSON.parse(argumentsJson) as unknown,
      }));
      expect(calls).toHaveLength(blockTypes(interaction).filter((type) => type === 'tool_use').length);
      const turn = replayedTurn(recording, index);
      if (turn !== undefined) {
        const items = (stop.message.native?.items ?? []) as readonly Block[];
        // Once the user writes again, the Python adapter leaves out the thinking of the finished turn.
        expect(stop.reason === 'end_turn' ? items.filter((block) => block.type !== 'thinking') : items).toEqual(turn);
        expect(calls).toEqual(turn.filter((block) => block.type === 'tool_use'));
      }
    }
  });
});
