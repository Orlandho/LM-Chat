// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Provider-neutral types shared by the providers, the MCP client and the agent loop.
 *
 * A provider turns a {@link ChatRequest} into one async stream of {@link StreamEvent}s
 * that always ends with exactly one terminal event: `stop` (success) or `error`.
 * Providers never throw from the stream; errors, including an abort, are reported
 * in-band so the caller always knows how a request ended.
 */

export type ProviderName = 'openai' | 'anthropic' | 'gemini';

/** A JSON Schema object that describes a tool's arguments. */
export type JsonSchema = Readonly<Record<string, unknown>>;

/** A tool the model may call. `name` already satisfies every provider's name rules. */
export interface ToolSpec {
  readonly name: string;
  readonly description: string;
  /** JSON Schema with `type: "object"` at the top level. */
  readonly inputSchema: JsonSchema;
  /** True only when the tool server declared `readOnlyHint: true`. */
  readonly readOnly: boolean;
  /**
   * For a tool that is not read-only: whether it may destroy data. MCP's default for a
   * missing `destructiveHint` is true, so only an explicit `false` clears it.
   */
  readonly destructive?: boolean;
}

/** One function call requested by the model. `argumentsJson` is the raw, unparsed text. */
export interface ToolCall {
  readonly id: string;
  readonly name: string;
  readonly argumentsJson: string;
}

/**
 * Provider-native content of an assistant turn, kept so it can be sent back unchanged
 * to the same provider: OpenAI reasoning items with encrypted content, Anthropic
 * thinking blocks with signatures, Gemini parts with thought signatures.
 */
export interface NativeTurn {
  readonly provider: ProviderName;
  readonly items: readonly unknown[];
}

export interface UserMessage {
  readonly role: 'user';
  readonly content: string;
}

export interface AssistantMessage {
  readonly role: 'assistant';
  readonly content: string;
  readonly toolCalls: readonly ToolCall[];
  readonly native?: NativeTurn;
}

export interface ToolResultMessage {
  readonly role: 'tool';
  readonly callId: string;
  readonly name: string;
  readonly content: string;
  readonly isError: boolean;
}

export type Message = UserMessage | AssistantMessage | ToolResultMessage;

/** Why the model stopped generating. */
export type StopReason = 'end_turn' | 'tool_use' | 'max_tokens' | 'refusal' | 'content_filter' | 'other';

export interface Usage {
  readonly inputTokens: number;
  readonly outputTokens: number;
  /** Input tokens served from a prompt cache, when the provider reports them. */
  readonly cachedInputTokens?: number;
  /** Reasoning or thinking tokens, when the provider reports them separately. */
  readonly reasoningTokens?: number;
}

/** The output limit that every provider sends when the request does not set one. */
export const DEFAULT_MAX_OUTPUT_TOKENS = 8192;

export type ProviderErrorKind =
  | 'auth'
  | 'permission'
  | 'bad_request'
  | 'not_found'
  | 'rate_limit'
  | 'overloaded'
  | 'server'
  | 'timeout'
  | 'connection'
  | 'aborted'
  | 'protocol'
  | 'unknown';

export interface ProviderErrorInfo {
  readonly kind: ProviderErrorKind;
  /** Human-readable text with anything that looks like a credential removed. */
  readonly message: string;
  readonly status?: number;
  /** Seconds the provider asked to wait (from `retry-after`), when it said so. */
  readonly retryAfterSeconds?: number;
}

export type StreamEvent =
  | { readonly type: 'text_delta'; readonly text: string }
  | { readonly type: 'tool_call_start'; readonly index: number; readonly id: string; readonly name: string }
  | { readonly type: 'tool_call_delta'; readonly index: number; readonly argumentsDelta: string }
  | {
      readonly type: 'tool_call_end';
      readonly index: number;
      readonly id: string;
      readonly name: string;
      readonly argumentsJson: string;
    }
  | { readonly type: 'usage'; readonly usage: Usage }
  | { readonly type: 'stop'; readonly reason: StopReason; readonly message: AssistantMessage }
  | { readonly type: 'error'; readonly error: ProviderErrorInfo };

export type TerminalEvent = Extract<StreamEvent, { type: 'stop' | 'error' }>;

export interface ChatRequest {
  readonly system?: string;
  readonly messages: readonly Message[];
  readonly tools: readonly ToolSpec[];
  /** `none` keeps the tool definitions but forbids calls (used for the final answer). */
  readonly toolChoice: 'auto' | 'none';
  readonly maxOutputTokens?: number;
}

/** The `fetch` signature the three SDKs accept; tests inject a fake one. */
export type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

export interface ProviderOptions {
  /** Read by the caller from the environment; never logged. */
  readonly apiKey: string;
  readonly model: string;
  readonly fetch?: FetchLike;
  /** SDK-level retries for 408/409/429/5xx and connection errors. Default 2. */
  readonly maxRetries?: number;
  readonly baseURL?: string;
}

/** One provider bound to one model. */
export interface ChatProvider {
  readonly name: ProviderName;
  readonly model: string;
  /** Streams one model response. Never throws; the last event is `stop` or `error`. */
  stream(request: ChatRequest, signal?: AbortSignal): AsyncIterable<StreamEvent>;
}
