// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Anthropic Messages API adapter (streaming, tool use).
 *
 * Sources:
 * - Stream events (`message_start`, `content_block_start` / `_delta` / `_stop`,
 *   `message_delta`, `message_stop`, in-stream `error`), `input_json_delta.partial_json`
 *   accumulation: https://platform.claude.com/docs/en/build-with-claude/streaming
 * - `tool_use` / `tool_result` blocks; parallel results go back in one user message:
 *   https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use
 * - Stop reasons (`refusal`, `max_tokens` with a cut-off `tool_use`):
 *   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
 * - Thinking blocks are returned unchanged within a tool-use turn; to turn tools off
 *   for one request keep `tools` and send `tool_choice: none`:
 *   https://platform.claude.com/docs/en/build-with-claude/thinking
 *
 * No `thinking`, `temperature` or `top_p` is sent: Claude 5 models think adaptively by
 * default, and API version 2026-10-21 (sent by this SDK) rejects sampling parameters.
 */
import Anthropic from '@anthropic-ai/sdk';
import type {
  ContentBlockParam,
  MessageCreateParamsStreaming,
  MessageParam,
  RawMessageStreamEvent,
  StopReason as AnthropicStopReason,
  ToolResultBlockParam,
} from '@anthropic-ai/sdk/resources/messages';
import { toAnthropicTool } from '../schema.ts';
import type {
  ChatProvider,
  ChatRequest,
  Message,
  ProviderOptions,
  StopReason,
  StreamEvent,
  ToolCall,
} from '../types.ts';
import { DEFAULT_MAX_OUTPUT_TOKENS } from '../types.ts';
import { endedEarly, toProviderError } from './errors.ts';

export class AnthropicProvider implements ChatProvider {
  readonly name = 'anthropic' as const;
  readonly model: string;
  readonly #client: Anthropic;
  readonly #apiKey: string;

  constructor(options: ProviderOptions) {
    this.model = options.model;
    this.#apiKey = options.apiKey;
    this.#client = new Anthropic({
      apiKey: options.apiKey,
      authToken: null,
      maxRetries: options.maxRetries ?? 2,
      ...(options.fetch === undefined ? {} : { fetch: options.fetch }),
      ...(options.baseURL === undefined ? {} : { baseURL: options.baseURL }),
    });
  }

  async *stream(request: ChatRequest, signal?: AbortSignal): AsyncGenerator<StreamEvent> {
    try {
      const events = await this.#client.messages.create(buildAnthropicRequest(this.model, request), {
        ...(signal === undefined ? {} : { signal }),
      });
      yield* translateAnthropicStream(events, signal);
    } catch (error) {
      yield { type: 'error', error: toProviderError(error, signal, this.#apiKey) };
    }
  }
}

export function buildAnthropicRequest(model: string, request: ChatRequest): MessageCreateParamsStreaming {
  return {
    model,
    max_tokens: request.maxOutputTokens ?? DEFAULT_MAX_OUTPUT_TOKENS,
    messages: toAnthropicMessages(request.messages),
    ...(request.system === undefined ? {} : { system: request.system }),
    ...(request.tools.length === 0
      ? {}
      : { tools: request.tools.map(toAnthropicTool), tool_choice: { type: request.toolChoice } }),
    stream: true,
  };
}

export function toAnthropicMessages(messages: readonly Message[]): MessageParam[] {
  const out: MessageParam[] = [];
  let pendingResults: ToolResultBlockParam[] = [];
  const flush = (): void => {
    if (pendingResults.length > 0) {
      out.push({ role: 'user', content: pendingResults });
      pendingResults = [];
    }
  };
  for (const message of messages) {
    if (message.role === 'tool') {
      pendingResults.push({
        type: 'tool_result',
        tool_use_id: message.callId,
        content: message.content,
        ...(message.isError ? { is_error: true } : {}),
      });
      continue;
    }
    flush();
    if (message.role === 'user') {
      out.push({ role: 'user', content: message.content });
    } else {
      let content: ContentBlockParam[];
      if (message.native?.provider === 'anthropic') {
        content = message.native.items as ContentBlockParam[];
      } else {
        content = [];
        if (message.content !== '') content.push({ type: 'text', text: message.content });
        for (const call of message.toolCalls) {
          content.push({ type: 'tool_use', id: call.id, name: call.name, input: parseObject(call.argumentsJson) });
        }
      }
      // The API rejects an assistant turn with no content blocks.
      if (content.length > 0) out.push({ role: 'assistant', content });
    }
  }
  flush();
  return out;
}

/** Parses a tool input for replay; the API requires an object even for a broken call. */
function parseObject(json: string): Record<string, unknown> {
  try {
    const value: unknown = JSON.parse(json);
    return typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

function mapStopReason(reason: AnthropicStopReason | null): StopReason {
  switch (reason) {
    case 'end_turn':
    case 'stop_sequence':
      return 'end_turn';
    case 'tool_use':
      return 'tool_use';
    case 'max_tokens':
    case 'model_context_window_exceeded':
      return 'max_tokens';
    case 'refusal':
      return 'refusal';
    default:
      return 'other';
  }
}

type BlockState =
  | { kind: 'text'; text: string }
  | { kind: 'tool'; index: number; id: string; name: string; json: string; initialInput: unknown }
  | { kind: 'thinking'; thinking: string; signature: string }
  | { kind: 'redacted'; data: string }
  | { kind: 'other' };

/** Turns the SDK's raw event stream into unified events. Exported for unit tests. */
export async function* translateAnthropicStream(
  events: AsyncIterable<RawMessageStreamEvent>,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const blocks = new Map<number, BlockState>();
  let toolCount = 0;
  let inputTokens = 0;
  let cachedInputTokens = 0;
  let outputTokens = 0;
  let reasoningTokens = 0;
  let stopReason: AnthropicStopReason | null = null;
  for await (const event of events) {
    switch (event.type) {
      case 'message_start': {
        const usage = event.message.usage;
        inputTokens = usage.input_tokens;
        cachedInputTokens = usage.cache_read_input_tokens ?? 0;
        outputTokens = usage.output_tokens;
        break;
      }
      case 'content_block_start': {
        const block = event.content_block;
        if (block.type === 'text') {
          blocks.set(event.index, { kind: 'text', text: block.text });
          if (block.text !== '') yield { type: 'text_delta', text: block.text };
        } else if (block.type === 'tool_use') {
          const state: BlockState = {
            kind: 'tool',
            index: toolCount++,
            id: block.id,
            name: block.name,
            json: '',
            initialInput: block.input,
          };
          blocks.set(event.index, state);
          yield { type: 'tool_call_start', index: state.index, id: state.id, name: state.name };
        } else if (block.type === 'thinking') {
          blocks.set(event.index, { kind: 'thinking', thinking: block.thinking, signature: block.signature });
        } else if (block.type === 'redacted_thinking') {
          blocks.set(event.index, { kind: 'redacted', data: block.data });
        } else {
          blocks.set(event.index, { kind: 'other' });
        }
        break;
      }
      case 'content_block_delta': {
        const state = blocks.get(event.index);
        const delta = event.delta;
        if (state?.kind === 'text' && delta.type === 'text_delta') {
          state.text += delta.text;
          yield { type: 'text_delta', text: delta.text };
        } else if (state?.kind === 'tool' && delta.type === 'input_json_delta') {
          state.json += delta.partial_json;
          yield { type: 'tool_call_delta', index: state.index, argumentsDelta: delta.partial_json };
        } else if (state?.kind === 'thinking' && delta.type === 'thinking_delta') {
          state.thinking += delta.thinking;
        } else if (state?.kind === 'thinking' && delta.type === 'signature_delta') {
          state.signature = delta.signature;
        }
        break;
      }
      case 'content_block_stop': {
        const state = blocks.get(event.index);
        if (state?.kind === 'tool') {
          // A tool without arguments may send no delta; its input is then in the start event.
          if (state.json === '') state.json = JSON.stringify(state.initialInput ?? {});
          yield { type: 'tool_call_end', index: state.index, id: state.id, name: state.name, argumentsJson: state.json };
        }
        break;
      }
      case 'message_delta':
        stopReason = event.delta.stop_reason ?? stopReason;
        outputTokens = event.usage.output_tokens;
        // Typed as `number | null`, but older API versions leave it out of message_delta.
        if (typeof event.usage.input_tokens === 'number') inputTokens = event.usage.input_tokens;
        reasoningTokens = event.usage.output_tokens_details?.thinking_tokens ?? reasoningTokens;
        break;
      case 'message_stop': {
        yield {
          type: 'usage',
          usage: {
            inputTokens,
            outputTokens,
            ...(cachedInputTokens > 0 ? { cachedInputTokens } : {}),
            ...(reasoningTokens > 0 ? { reasoningTokens } : {}),
          },
        };
        const { text, toolCalls, native } = assemble(blocks);
        yield {
          type: 'stop',
          reason: mapStopReason(stopReason),
          message: { role: 'assistant', content: text, toolCalls, native: { provider: 'anthropic', items: native } },
        };
        return;
      }
    }
  }
  yield endedEarly(signal, 'The stream ended before message_stop.');
}

function assemble(blocks: Map<number, BlockState>): {
  text: string;
  toolCalls: ToolCall[];
  native: ContentBlockParam[];
} {
  let text = '';
  const toolCalls: ToolCall[] = [];
  const native: ContentBlockParam[] = [];
  const ordered = [...blocks.entries()].sort(([a], [b]) => a - b);
  for (const [, state] of ordered) {
    switch (state.kind) {
      case 'text':
        text += state.text;
        if (state.text !== '') native.push({ type: 'text', text: state.text });
        break;
      case 'tool':
        toolCalls.push({ id: state.id, name: state.name, argumentsJson: state.json });
        native.push({ type: 'tool_use', id: state.id, name: state.name, input: parseObject(state.json) });
        break;
      case 'thinking':
        native.push({ type: 'thinking', thinking: state.thinking, signature: state.signature });
        break;
      case 'redacted':
        native.push({ type: 'redacted_thinking', data: state.data });
        break;
      case 'other':
        break;
    }
  }
  return { text, toolCalls, native };
}
