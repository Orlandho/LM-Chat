// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Gemini API adapter (`streamGenerateContent`, function calling).
 *
 * Sources:
 * - `generateContent` function calling (`functionCall` / `functionResponse` parts in
 *   `contents`, history managed by the client):
 *   https://ai.google.dev/gemini-api/docs/migrate-to-interactions#function-calling
 * - Thought signatures (`Part.thoughtSignature`, "an opaque signature for the thought so
 *   it can be reused in subsequent requests"): every part of the model turn is sent back
 *   exactly as received: https://ai.google.dev/gemini-api/docs/thinking#signatures
 * - SDK: `ai.models.generateContentStream`, `httpOptions.fetch`, `httpOptions.retryOptions`,
 *   `config.abortSignal` (@google/genai 3.11).
 *
 * Function calls arrive whole (no argument deltas), so each one produces a start, one
 * delta with the full JSON and an end event. When a call has no `id`, the adapter
 * makes one up and leaves it out of the `functionResponse`, which then matches by name.
 */
import { randomUUID } from 'node:crypto';
import {
  FinishReason,
  FunctionCallingConfigMode,
  FunctionResponse,
  GoogleGenAI,
  type Content,
  type GenerateContentParameters,
  type GenerateContentResponse,
  type Part,
} from '@google/genai';
import { toGeminiDeclaration } from '../schema.ts';
import type {
  ChatProvider,
  ChatRequest,
  Message,
  ProviderOptions,
  StopReason,
  StreamEvent,
  ToolCall,
  ToolResultMessage,
  Usage,
} from '../types.ts';
import { endedEarly, toProviderError } from './errors.ts';

const DEFAULT_MAX_OUTPUT_TOKENS = 8192;
/** Prefix of call ids made up by this adapter; such ids are never sent to the API. */
export const SYNTHETIC_ID_PREFIX = 'lmchat-gemini-';

export class GeminiProvider implements ChatProvider {
  readonly name = 'gemini' as const;
  readonly model: string;
  readonly #client: GoogleGenAI;

  constructor(options: ProviderOptions) {
    this.model = options.model;
    const retries = options.maxRetries ?? 2;
    this.#client = new GoogleGenAI({
      apiKey: options.apiKey,
      httpOptions: {
        // Without retryOptions the SDK makes a single attempt.
        ...(retries > 0 ? { retryOptions: { attempts: retries + 1 } } : {}),
        ...(options.fetch === undefined ? {} : { fetch: options.fetch }),
        ...(options.baseURL === undefined ? {} : { baseUrl: options.baseURL }),
      },
    });
  }

  async *stream(request: ChatRequest, signal?: AbortSignal): AsyncGenerator<StreamEvent> {
    try {
      const chunks = await this.#client.models.generateContentStream(
        buildGeminiRequest(this.model, request, signal),
      );
      yield* translateGeminiStream(chunks, signal);
    } catch (error) {
      yield { type: 'error', error: toProviderError(error, signal) };
    }
  }
}

export function buildGeminiRequest(model: string, request: ChatRequest, signal?: AbortSignal): GenerateContentParameters {
  return {
    model,
    contents: toGeminiContents(request.messages),
    config: {
      ...(request.system === undefined ? {} : { systemInstruction: request.system }),
      ...(request.tools.length === 0
        ? {}
        : {
            tools: [{ functionDeclarations: request.tools.map(toGeminiDeclaration) }],
            toolConfig: {
              functionCallingConfig: {
                mode: request.toolChoice === 'none' ? FunctionCallingConfigMode.NONE : FunctionCallingConfigMode.AUTO,
              },
            },
          }),
      maxOutputTokens: request.maxOutputTokens ?? DEFAULT_MAX_OUTPUT_TOKENS,
      ...(signal === undefined ? {} : { abortSignal: signal }),
    },
  };
}

function functionResponsePart(result: ToolResultMessage): Part {
  const functionResponse = new FunctionResponse();
  if (!result.callId.startsWith(SYNTHETIC_ID_PREFIX)) functionResponse.id = result.callId;
  functionResponse.name = result.name;
  functionResponse.response = result.isError ? { error: result.content } : { output: result.content };
  return { functionResponse };
}

export function toGeminiContents(messages: readonly Message[]): Content[] {
  const out: Content[] = [];
  let pending: Part[] = [];
  const flush = (): void => {
    if (pending.length > 0) {
      out.push({ role: 'user', parts: pending });
      pending = [];
    }
  };
  for (const message of messages) {
    if (message.role === 'tool') {
      pending.push(functionResponsePart(message));
      continue;
    }
    flush();
    if (message.role === 'user') {
      out.push({ role: 'user', parts: [{ text: message.content }] });
      continue;
    }
    let parts: Part[];
    if (message.native?.provider === 'gemini') {
      parts = message.native.items as Part[];
    } else {
      parts = [];
      if (message.content !== '') parts.push({ text: message.content });
      for (const call of message.toolCalls) {
        parts.push({
          functionCall: {
            ...(call.id.startsWith(SYNTHETIC_ID_PREFIX) ? {} : { id: call.id }),
            name: call.name,
            args: parseArgs(call.argumentsJson),
          },
        });
      }
    }
    if (parts.length > 0) out.push({ role: 'model', parts });
  }
  flush();
  return out;
}

function parseArgs(json: string): Record<string, unknown> {
  try {
    const value: unknown = JSON.parse(json);
    return typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

const FILTER_REASONS = new Set<string>([
  FinishReason.SAFETY,
  FinishReason.RECITATION,
  FinishReason.BLOCKLIST,
  FinishReason.PROHIBITED_CONTENT,
  FinishReason.SPII,
  FinishReason.IMAGE_SAFETY,
  FinishReason.IMAGE_PROHIBITED_CONTENT,
]);

function mapFinishReason(reason: string | undefined, hasCalls: boolean, blocked: boolean): StopReason {
  if (blocked) return 'content_filter';
  if (reason === FinishReason.MAX_TOKENS) return 'max_tokens';
  if (reason !== undefined && FILTER_REASONS.has(reason)) return 'content_filter';
  if (hasCalls) return 'tool_use';
  if (reason === FinishReason.STOP) return 'end_turn';
  return 'other';
}

/** Turns the SDK's chunk stream into unified events. Exported for unit tests. */
export async function* translateGeminiStream(
  chunks: AsyncIterable<GenerateContentResponse>,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const parts: Part[] = [];
  const toolCalls: ToolCall[] = [];
  let text = '';
  let usage: Usage | undefined;
  let finishReason: string | undefined;
  let blocked = false;
  for await (const chunk of chunks) {
    if (chunk.promptFeedback?.blockReason !== undefined) blocked = true;
    const metadata = chunk.usageMetadata;
    if (metadata !== undefined) {
      const thoughts = metadata.thoughtsTokenCount ?? 0;
      const cached = metadata.cachedContentTokenCount ?? 0;
      usage = {
        inputTokens: metadata.promptTokenCount ?? 0,
        outputTokens: (metadata.candidatesTokenCount ?? 0) + thoughts,
        ...(cached > 0 ? { cachedInputTokens: cached } : {}),
        ...(thoughts > 0 ? { reasoningTokens: thoughts } : {}),
      };
    }
    const candidate = chunk.candidates?.[0];
    for (const part of candidate?.content?.parts ?? []) {
      parts.push(part);
      const call = part.functionCall;
      if (call !== undefined) {
        const index = toolCalls.length;
        const id = call.id ?? `${SYNTHETIC_ID_PREFIX}${randomUUID()}`;
        const name = call.name ?? '';
        const argumentsJson = JSON.stringify(call.args ?? {});
        toolCalls.push({ id, name, argumentsJson });
        yield { type: 'tool_call_start', index, id, name };
        yield { type: 'tool_call_delta', index, argumentsDelta: argumentsJson };
        yield { type: 'tool_call_end', index, id, name, argumentsJson };
      } else if (typeof part.text === 'string' && part.thought !== true && part.text !== '') {
        text += part.text;
        yield { type: 'text_delta', text: part.text };
      }
    }
    if (candidate?.finishReason !== undefined) finishReason = candidate.finishReason;
  }
  if (signal?.aborted === true) {
    yield endedEarly(signal, 'aborted');
    return;
  }
  if (usage !== undefined) yield { type: 'usage', usage };
  yield {
    type: 'stop',
    reason: mapFinishReason(finishReason, toolCalls.length > 0, blocked),
    message: { role: 'assistant', content: text, toolCalls, native: { provider: 'gemini', items: parts } },
  };
}
