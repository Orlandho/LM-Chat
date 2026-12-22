// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import type { ChatProvider, ChatRequest, StopReason, StreamEvent, ToolSpec } from '../../src/types.ts';

export async function collect<T>(stream: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of stream) items.push(item);
  return items;
}

export function lastOf<T extends { type: string }, K extends T['type']>(events: readonly T[], type: K): Extract<T, { type: K }> {
  const found = [...events].reverse().find((event) => event.type === type);
  if (found === undefined) throw new Error(`no ${type} event`);
  return found as Extract<T, { type: K }>;
}

export function ofType<T extends { type: string }, K extends T['type']>(events: readonly T[], type: K): Extract<T, { type: K }>[] {
  return events.filter((event) => event.type === type) as Extract<T, { type: K }>[];
}

export const WEATHER_TOOL: ToolSpec = {
  name: 'mcp__lmchat-test__get_weather',
  description: 'Current weather for a city.',
  inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
  readOnly: true,
};

export const NOTE_TOOL: ToolSpec = {
  name: 'mcp__lmchat-test__write_note',
  description: 'Stores a note.',
  inputSchema: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] },
  readOnly: false,
};

export const REQUEST: ChatRequest = {
  system: 'Be brief.',
  messages: [{ role: 'user', content: 'Weather in Paris?' }],
  tools: [WEATHER_TOOL],
  toolChoice: 'auto',
};

/** A provider that replays scripted responses, one per request, and records requests. */
export class ScriptedProvider implements ChatProvider {
  readonly name = 'openai' as const;
  readonly model = 'scripted';
  readonly defaultMaxOutputTokens = 8192;
  readonly requests: ChatRequest[] = [];
  readonly #script: (readonly StreamEvent[])[];

  constructor(script: readonly (readonly StreamEvent[])[]) {
    this.#script = [...script];
  }

  async *stream(request: ChatRequest): AsyncGenerator<StreamEvent> {
    this.requests.push(structuredClone(request));
    const events = this.#script.shift();
    if (events === undefined) throw new Error('no scripted response left');
    for (const event of events) {
      await Promise.resolve();
      yield event;
    }
  }
}

let counter = 0;

/** A response that requests the given calls. */
export function toolResponse(
  calls: readonly { name: string; args: string; id?: string }[],
  reason: StopReason = 'tool_use',
): StreamEvent[] {
  const toolCalls = calls.map((call) => ({ id: call.id ?? `call_${String(++counter)}`, name: call.name, argumentsJson: call.args }));
  return [
    ...toolCalls.flatMap((call, index): StreamEvent[] => [
      { type: 'tool_call_start', index, id: call.id, name: call.name },
      { type: 'tool_call_delta', index, argumentsDelta: call.argumentsJson },
      { type: 'tool_call_end', index, id: call.id, name: call.name, argumentsJson: call.argumentsJson },
    ]),
    { type: 'usage', usage: { inputTokens: 10, outputTokens: 5 } },
    { type: 'stop', reason, message: { role: 'assistant', content: '', toolCalls } },
  ];
}

/** A plain text response. */
export function textResponse(text: string): StreamEvent[] {
  return [
    { type: 'text_delta', text },
    { type: 'usage', usage: { inputTokens: 20, outputTokens: 7, cachedInputTokens: 2, reasoningTokens: 1 } },
    { type: 'stop', reason: 'end_turn', message: { role: 'assistant', content: text, toolCalls: [] } },
  ];
}
