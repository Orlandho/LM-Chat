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
 * - Stop reasons (`max_tokens` with a cut-off `tool_use`, `schema_enforcement_failed`):
 *   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
 * - Refusals: `stop_details` with `category` and `explanation`, both nullable; the partial
 *   output is discarded:
 *   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/reference/responses
 * - `usage.input_tokens` leaves out the tokens read from and written to the cache:
 *   https://platform.claude.com/docs/en/build-with-claude/prompt-caching
 * - Thinking blocks are returned unchanged within a tool-use turn; to turn tools off
 *   for one request keep `tools` and send `tool_choice: none`:
 *   https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions
 * - System messages after tool results, and the models that accept them:
 *   https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
 *
 * No `thinking`, `temperature` or `top_p` is sent: Claude 5 models think adaptively by
 * default, and API version 2026-10-21 (sent by this SDK) rejects sampling parameters.
 */
import Anthropic from '@anthropic-ai/sdk';
import type {
  ContentBlockParam,
  MessageCreateParamsStreaming,
  MessageDeltaUsage,
  MessageParam,
  RawMessageStreamEvent,
  RefusalStopDetails,
  ToolResultBlockParam,
} from '@anthropic-ai/sdk/resources/messages';
import { replayArguments } from '../replay.ts';
import { toAnthropicTool } from '../schema.ts';
import { sliceText } from '../terminal.ts';
import type {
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

export class AnthropicProvider implements ChatProvider {
  readonly name = 'anthropic' as const;
  readonly model: string;
  readonly defaultMaxOutputTokens: number;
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
    // The client's URL, because the SDK also reads it from the environment.
    this.defaultMaxOutputTokens = outputLimitFor(this.#client.baseURL, 'anthropic.com');
  }

  async *stream(request: ChatRequest, signal?: AbortSignal): AsyncGenerator<StreamEvent> {
    try {
      const events = await this.#client.messages.create(buildAnthropicRequest(this.model, request, this.defaultMaxOutputTokens), {
        ...(signal === undefined ? {} : { signal }),
      });
      yield* translateAnthropicStream(events, signal, this.#apiKey);
    } catch (error) {
      yield { type: 'error', error: toProviderError(error, signal, this.#apiKey) };
    }
  }
}

export function buildAnthropicRequest(
  model: string,
  request: ChatRequest,
  defaultLimit = CLOUD_MAX_OUTPUT_TOKENS,
): MessageCreateParamsStreaming {
  const messages = toAnthropicMessages(request.messages);
  if (request.notice !== undefined) addNotice(messages, request.notice, model);
  return {
    model,
    max_tokens: request.maxOutputTokens ?? defaultLimit,
    messages,
    ...(request.system === undefined ? {} : { system: request.system }),
    ...(request.tools.length === 0
      ? {}
      : { tools: request.tools.map(toAnthropicTool), tool_choice: { type: request.toolChoice } }),
    stream: true,
  };
}

/**
 * The models documented to accept `role: "system"` inside `messages`. Any other model,
 * including those of other servers, could answer with a 400. It matches by prefix, so it also
 * takes later names of the same families (`claude-opus-5-7`, for example): that they accept
 * it too is an assumption.
 */
const TAKES_SYSTEM_MESSAGES = /^claude-(opus-4-8|(fable|mythos|opus)-5|(sonnet|haiku)-5-[56])(-|$)/;

/**
 * Adds the notice after everything already sent: `system`, `tools` and the earlier messages
 * have to stay the same for signed thinking to be valid. For a model without system messages
 * the docs advise a text block in the user message, where it goes after the tool results.
 */
function addNotice(messages: MessageParam[], notice: string, model: string): void {
  const last = messages.at(-1);
  if (last?.role === 'user' && !TAKES_SYSTEM_MESSAGES.test(model)) {
    const content: ContentBlockParam[] = typeof last.content === 'string' ? [{ type: 'text', text: last.content }] : last.content;
    messages[messages.length - 1] = { role: 'user', content: [...content, { type: 'text', text: notice }] };
  } else {
    messages.push({ role: last?.role === 'user' ? 'system' : 'user', content: notice });
  }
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
          content.push({ type: 'tool_use', id: call.id, name: call.name, input: replayArguments(call.argumentsJson) });
        }
      }
      // The API rejects an assistant turn with no content blocks.
      if (content.length > 0) out.push({ role: 'assistant', content });
    }
  }
  flush();
  return out;
}

/** Takes any text: the API can send stop reasons that this SDK version does not list. */
function mapStopReason(reason: string | null): StopReason {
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

/** Why a response cannot be used at all, or `undefined` when it can. */
function unusable(reason: string | null, hasCalls: boolean): ProviderErrorInfo | undefined {
  if (reason === 'schema_enforcement_failed') {
    const message = "The model's output never matched a tool or output schema (schema_enforcement_failed), so it was discarded.";
    return { kind: 'protocol', message };
  }
  // Calls are complete only after tool_use. The loop answers those cut off by max_tokens.
  if (!hasCalls || reason === 'tool_use' || reason === 'max_tokens' || reason === 'refusal') return undefined;
  if (reason === 'model_context_window_exceeded') {
    return { kind: 'bad_request', message: "The response filled the model's context window inside a tool call; no call was run." };
  }
  return { kind: 'protocol', message: `The model stopped with ${reasonName(reason)} after requesting tools; no call was run.` };
}

function reasonName(reason: string | null): string {
  return reason === null ? 'no stop reason' : `stop reason '${sliceText(reason, 40)}'`;
}

/** Display text for the stops that the unified reason does not explain. */
function stopDetail(reason: string | null, details: RefusalStopDetails | null, secret?: string): string | undefined {
  if (reason === 'refusal') {
    const category = details?.category ?? null;
    const explanation = details?.explanation ?? null;
    const text = `the model declined this request${category === null ? '' : ` (${category})`}`;
    return redact(explanation === null ? text : `${text}: ${explanation}`, secret);
  }
  if (reason === 'model_context_window_exceeded') return "the answer was cut off because it filled the model's context window";
  if (reason === 'pause_turn') return 'the provider paused the turn before it was finished (pause_turn)';
  if (mapStopReason(reason) === 'other') return `the answer may be incomplete: the model stopped with ${reasonName(reason)}`;
  return undefined;
}

interface TokenCounts {
  /** True after `message_start`, which has the first counts. */
  started: boolean;
  uncached: number;
  cacheRead: number;
  cacheWrite: number;
  output: number;
  thinking: number;
}

/** Keeps the counts an event reports. They are cumulative, and any event may leave some out. */
function readCounts(counts: TokenCounts, usage: Partial<MessageDeltaUsage> | null | undefined): void {
  counts.uncached = usage?.input_tokens ?? counts.uncached;
  counts.cacheRead = usage?.cache_read_input_tokens ?? counts.cacheRead;
  counts.cacheWrite = usage?.cache_creation_input_tokens ?? counts.cacheWrite;
  counts.output = usage?.output_tokens ?? counts.output;
  counts.thinking = usage?.output_tokens_details?.thinking_tokens ?? counts.thinking;
}

function toUsage(counts: TokenCounts, final: boolean): Usage {
  return {
    inputTokens: counts.uncached + counts.cacheRead + counts.cacheWrite,
    outputTokens: counts.output,
    ...(counts.cacheRead > 0 ? { cachedInputTokens: counts.cacheRead } : {}),
    ...(counts.cacheWrite > 0 ? { cacheWriteInputTokens: counts.cacheWrite } : {}),
    ...(counts.thinking > 0 ? { reasoningTokens: counts.thinking } : {}),
    ...(final ? {} : { partial: true }),
  };
}

type BlockState =
  | { kind: 'text'; text: string }
  | { kind: 'tool'; index: number; id: string; name: string; json: string; initialInput: unknown }
  | { kind: 'thinking'; thinking: string; signature: string }
  | { kind: 'redacted'; data: string }
  | { kind: 'other' };

/**
 * Turns the SDK's raw event stream into unified events; `secret` is removed from display text.
 * A stream that fails or is cut off after `message_start` was billed, so the counts received
 * until then are reported as partial before the error.
 */
export async function* translateAnthropicStream(
  events: AsyncIterable<RawMessageStreamEvent>,
  signal?: AbortSignal,
  secret?: string,
): AsyncGenerator<StreamEvent> {
  const counts: TokenCounts = { started: false, uncached: 0, cacheRead: 0, cacheWrite: 0, output: 0, thinking: 0 };
  try {
    if (yield* translateEvents(events, counts, secret)) return;
  } catch (error) {
    if (counts.started) yield { type: 'usage', usage: toUsage(counts, false) };
    throw error;
  }
  if (counts.started) yield { type: 'usage', usage: toUsage(counts, false) };
  yield endedEarly(signal, 'The stream ended before message_stop.');
}

/** Returns true once it has yielded a terminal event, and false when the stream was cut off. */
async function* translateEvents(
  events: AsyncIterable<RawMessageStreamEvent>,
  counts: TokenCounts,
  secret: string | undefined,
): AsyncGenerator<StreamEvent, boolean> {
  const blocks = new Map<number, BlockState>();
  let toolCount = 0;
  // The output count in message_start is only a first one; message_delta has the final one.
  let finalCount = false;
  let stopReason: string | null = null;
  let stopDetails: RefusalStopDetails | null = null;
  for await (const event of events) {
    switch (event.type) {
      case 'message_start':
        counts.started = true;
        readCounts(counts, event.message.usage);
        break;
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
      case 'message_delta': {
        stopReason = event.delta.stop_reason ?? stopReason;
        stopDetails = event.delta.stop_details ?? stopDetails;
        // Typed as always present, but a server or proxy may leave it out.
        const usage = event.usage as Partial<MessageDeltaUsage> | null | undefined;
        readCounts(counts, usage);
        finalCount ||= typeof usage?.output_tokens === 'number';
        break;
      }
      case 'message_stop': {
        yield { type: 'usage', usage: toUsage(counts, finalCount) };
        const { text, toolCalls, native } = assemble(blocks);
        const error = unusable(stopReason, toolCalls.length > 0);
        if (error !== undefined) {
          yield { type: 'error', error };
          return true;
        }
        const detail = stopDetail(stopReason, stopDetails, secret);
        yield {
          type: 'stop',
          reason: mapStopReason(stopReason),
          message:
            stopReason === 'refusal'
              ? { role: 'assistant', content: '', toolCalls: [] }
              : { role: 'assistant', content: text, toolCalls, native: { provider: 'anthropic', items: native } },
          ...(detail === undefined ? {} : { detail }),
        };
        return true;
      }
    }
  }
  return false;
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
        native.push({ type: 'tool_use', id: state.id, name: state.name, input: replayArguments(state.json) });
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
