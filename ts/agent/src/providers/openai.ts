// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * OpenAI Responses API adapter (streaming, function calling).
 *
 * Sources:
 * - Streaming events (`response.output_item.added`, `response.function_call_arguments.delta`,
 *   `response.output_item.done`, `response.output_text.delta`, `response.completed`,
 *   `response.incomplete`, `response.failed`, `error`):
 *   https://developers.openai.com/api/docs/guides/streaming-responses
 * - Function calls and `function_call_output` items:
 *   https://developers.openai.com/api/docs/guides/function-calling
 * - Stateless use (`store: false`) with reasoning items replayed through
 *   `include: ["reasoning.encrypted_content"]`:
 *   https://developers.openai.com/api/docs/guides/reasoning
 * - `instructions` apply only to the request that has them, so the notice goes there. A
 *   `developer` item after the tool outputs would also work at OpenAI, but the chat
 *   templates of local models may reject one in the middle of a conversation:
 *   https://developers.openai.com/api/docs/guides/conversation-state
 *
 * Every output item of a response is kept in `native` and sent back unchanged on the
 * next request, so reasoning carries across tool rounds without server-side state.
 */
import OpenAI from 'openai';
import type {
  ResponseCreateParamsStreaming,
  ResponseInputItem,
  ResponseOutputItem,
  ResponseStreamEvent,
  ResponseUsage,
} from 'openai/resources/responses/responses';
import { replayArgumentsJson } from '../replay.ts';
import { toOpenAITool } from '../schema.ts';
import type {
  AssistantMessage,
  ChatProvider,
  ChatRequest,
  Message,
  ProviderErrorInfo,
  ProviderOptions,
  StopReason,
  StreamEvent,
  ToolCall,
  Usage,
} from '../types.ts';
import { CLOUD_MAX_OUTPUT_TOKENS } from '../types.ts';
import { endedEarly, outputLimitFor, redact, toProviderError } from './errors.ts';
import { systemWithNotice } from './notice.ts';

export class OpenAIProvider implements ChatProvider {
  readonly name = 'openai' as const;
  readonly model: string;
  readonly defaultMaxOutputTokens: number;
  readonly #client: OpenAI;
  readonly #apiKey: string;

  constructor(options: ProviderOptions) {
    this.model = options.model;
    this.#apiKey = options.apiKey;
    this.#client = new OpenAI({
      apiKey: options.apiKey,
      maxRetries: options.maxRetries ?? 2,
      ...(options.fetch === undefined ? {} : { fetch: options.fetch }),
      ...(options.baseURL === undefined ? {} : { baseURL: options.baseURL }),
    });
    // The client's URL, because the SDK also reads it from the environment.
    this.defaultMaxOutputTokens = outputLimitFor(this.#client.baseURL, 'openai.com');
  }

  async *stream(request: ChatRequest, signal?: AbortSignal): AsyncGenerator<StreamEvent> {
    try {
      const events = await this.#client.responses.create(buildOpenAIRequest(this.model, request, this.defaultMaxOutputTokens), {
        ...(signal === undefined ? {} : { signal }),
      });
      yield* translateOpenAIStream(events, signal, this.#apiKey);
    } catch (error) {
      yield { type: 'error', error: toProviderError(error, signal, this.#apiKey) };
    }
  }
}

export function buildOpenAIRequest(
  model: string,
  request: ChatRequest,
  defaultLimit = CLOUD_MAX_OUTPUT_TOKENS,
): ResponseCreateParamsStreaming {
  const instructions = systemWithNotice(request);
  return {
    model,
    input: toOpenAIInput(request.messages),
    ...(instructions === undefined ? {} : { instructions }),
    ...(request.tools.length === 0
      ? {}
      : { tools: request.tools.map(toOpenAITool), tool_choice: request.toolChoice }),
    max_output_tokens: request.maxOutputTokens ?? defaultLimit,
    store: false,
    include: ['reasoning.encrypted_content'],
    stream: true,
  };
}

/** An output item as it goes back: unchanged, except for a call with broken arguments. */
function replayable(item: ResponseInputItem): ResponseInputItem {
  return item.type === 'function_call' ? { ...item, arguments: replayArgumentsJson(item.arguments) } : item;
}

export function toOpenAIInput(messages: readonly Message[]): ResponseInputItem[] {
  const input: ResponseInputItem[] = [];
  for (const message of messages) {
    if (message.role === 'user') {
      input.push({ role: 'user', content: message.content });
    } else if (message.role === 'tool') {
      input.push({ type: 'function_call_output', call_id: message.callId, output: message.content });
    } else if (message.native?.provider === 'openai') {
      input.push(...(message.native.items as ResponseInputItem[]).map(replayable));
    } else {
      if (message.content !== '') input.push({ role: 'assistant', content: message.content });
      for (const call of message.toolCalls) {
        input.push({ type: 'function_call', call_id: call.id, name: call.name, arguments: replayArgumentsJson(call.argumentsJson) });
      }
    }
  }
  return input;
}

function toUsage(usage: ResponseUsage | null | undefined): Usage | undefined {
  if (usage === null || usage === undefined) return undefined;
  const cached = usage.input_tokens_details.cached_tokens;
  const reasoning = usage.output_tokens_details.reasoning_tokens;
  return {
    inputTokens: usage.input_tokens,
    outputTokens: usage.output_tokens,
    ...(cached > 0 ? { cachedInputTokens: cached } : {}),
    ...(reasoning > 0 ? { reasoningTokens: reasoning } : {}),
  };
}

function failureKind(code: string | null | undefined): ProviderErrorInfo['kind'] {
  if (code === 'rate_limit_exceeded') return 'rate_limit';
  if (code === 'server_error' || code === 'vector_store_timeout') return 'server';
  if (code === undefined || code === null) return 'unknown';
  return 'bad_request';
}

interface CallState {
  readonly index: number;
  readonly id: string;
  readonly name: string;
  args: string;
}

/** Turns the SDK's event stream into unified events; `secret` is removed from error messages. */
export async function* translateOpenAIStream(
  events: AsyncIterable<ResponseStreamEvent>,
  signal?: AbortSignal,
  secret?: string,
): AsyncGenerator<StreamEvent> {
  const calls = new Map<number, CallState>();
  let text = '';
  let refusal = '';
  for await (const event of events) {
    switch (event.type) {
      case 'response.output_text.delta':
        text += event.delta;
        yield { type: 'text_delta', text: event.delta };
        break;
      case 'response.refusal.delta':
        refusal += event.delta;
        break;
      case 'response.output_item.added':
        if (event.item.type === 'function_call') {
          const state: CallState = { index: calls.size, id: event.item.call_id, name: event.item.name, args: '' };
          calls.set(event.output_index, state);
          yield { type: 'tool_call_start', index: state.index, id: state.id, name: state.name };
        }
        break;
      case 'response.function_call_arguments.delta': {
        const state = calls.get(event.output_index);
        if (state !== undefined) {
          state.args += event.delta;
          yield { type: 'tool_call_delta', index: state.index, argumentsDelta: event.delta };
        }
        break;
      }
      case 'response.output_item.done':
        if (event.item.type === 'function_call') {
          const state = calls.get(event.output_index);
          if (state !== undefined) {
            state.args = event.item.arguments;
            yield {
              type: 'tool_call_end',
              index: state.index,
              id: state.id,
              name: state.name,
              argumentsJson: state.args,
            };
          }
        }
        break;
      case 'response.completed':
      case 'response.incomplete': {
        const usage = toUsage(event.response.usage);
        if (usage !== undefined) yield { type: 'usage', usage };
        const output = event.response.output;
        const toolCalls = collectToolCalls(output);
        let reason: StopReason;
        if (event.type === 'response.incomplete') {
          const why = event.response.incomplete_details?.reason;
          reason = why === 'max_output_tokens' ? 'max_tokens' : why === 'content_filter' ? 'content_filter' : 'other';
        } else if (toolCalls.length > 0) {
          reason = 'tool_use';
        } else {
          reason = refusal !== '' && text === '' ? 'refusal' : 'end_turn';
        }
        const message: AssistantMessage = {
          role: 'assistant',
          content: text !== '' ? text : refusal,
          toolCalls,
          native: { provider: 'openai', items: output },
        };
        yield {
          type: 'stop',
          reason,
          message,
          ...(reason === 'refusal' ? { detail: redact(`the model declined this request: ${refusal}`, secret) } : {}),
        };
        return;
      }
      case 'response.failed': {
        const failure = event.response.error;
        const usage = toUsage(event.response.usage);
        if (usage !== undefined) yield { type: 'usage', usage };
        yield {
          type: 'error',
          error: {
            kind: failureKind(failure?.code),
            message: redact(failure?.message ?? 'The response failed.', secret),
          },
        };
        return;
      }
      case 'error':
        yield {
          type: 'error',
          error: { kind: failureKind(event.code), message: redact(event.message, secret) },
        };
        return;
      default:
        break;
    }
  }
  yield endedEarly(signal, 'The stream ended before the response completed.');
}

function collectToolCalls(output: readonly ResponseOutputItem[]): ToolCall[] {
  const calls: ToolCall[] = [];
  for (const item of output) {
    if (item.type === 'function_call') {
      calls.push({ id: item.call_id, name: item.name, argumentsJson: item.arguments });
    }
  }
  return calls;
}
