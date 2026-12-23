// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Maps errors thrown by the three SDKs to one {@link ProviderErrorInfo}.
 *
 * The SDKs expose the HTTP status on the error object (`status`), and the OpenAI and
 * Anthropic SDKs also expose the response headers (`headers`). Classification goes by
 * status first, then by the error's class name for transport failures, so it does not
 * depend on message text, which the providers may change.
 */
import { sliceText } from '../terminal.ts';
import { CLOUD_MAX_OUTPUT_TOKENS, LOCAL_MAX_OUTPUT_TOKENS } from '../types.ts';
import type { ProviderErrorInfo, ProviderErrorKind, StreamEvent } from '../types.ts';

/**
 * The terminal event for a stream that stopped before its final event. The OpenAI and
 * Anthropic SDKs end the iteration quietly on abort, so the signal decides the kind.
 */
export function endedEarly(signal: AbortSignal | undefined, message: string): StreamEvent {
  if (signal?.aborted === true) return { type: 'error', error: { kind: 'aborted', message: 'The request was aborted.' } };
  return { type: 'error', error: { kind: 'protocol', message } };
}

/** The default output limit for a server: `domain` is the vendor's own, anything else counts as local. */
export function outputLimitFor(baseURL: string, domain: string): number {
  const host = URL.canParse(baseURL) ? new URL(baseURL).hostname : '';
  return host === domain || host.endsWith(`.${domain}`) ? CLOUD_MAX_OUTPUT_TOKENS : LOCAL_MAX_OUTPUT_TOKENS;
}

const MAX_MESSAGE_CHARS = 500;

/** Patterns of provider credentials that must never reach a log or the terminal. */
const SECRET_PATTERNS: readonly RegExp[] = [
  /sk-[A-Za-z0-9_-]{8,}/g, // OpenAI and Anthropic (sk-ant-...)
  /AIza[0-9A-Za-z_-]{20,}/g, // Google API keys
  /(key=)[^&\s"']+/gi, // keys passed as a query parameter
  /(bearer\s+)[A-Za-z0-9._~+/=-]{8,}/gi,
];

/** Removes `secret` and anything that looks like a credential, and caps the length. */
export function redact(text: string, secret = ''): string {
  let out = secret === '' ? text : text.replaceAll(secret, '[REDACTED]');
  for (const pattern of SECRET_PATTERNS) {
    out = out.replace(pattern, (match: string, prefix?: string) =>
      typeof prefix === 'string' && match.startsWith(prefix) ? `${prefix}[REDACTED]` : '[REDACTED]',
    );
  }
  return out.length > MAX_MESSAGE_CHARS ? `${sliceText(out, MAX_MESSAGE_CHARS)}…` : out;
}

export function kindForStatus(status: number): ProviderErrorKind {
  if (status === 400 || status === 413 || status === 422) return 'bad_request';
  if (status === 401) return 'auth';
  if (status === 403) return 'permission';
  if (status === 404) return 'not_found';
  if (status === 408 || status === 504) return 'timeout';
  if (status === 429) return 'rate_limit';
  if (status === 503 || status === 529) return 'overloaded';
  if (status >= 500) return 'server';
  return 'unknown';
}

function retryAfterSeconds(headers: unknown): number | undefined {
  if (headers === null || typeof headers !== 'object' || !('get' in headers)) return undefined;
  const get = (headers as { get: (name: string) => string | null }).get.bind(headers);
  const ms = Number(get('retry-after-ms'));
  if (Number.isFinite(ms) && ms > 0) return ms / 1000;
  const raw = get('retry-after');
  if (raw === null) return undefined;
  const seconds = Number(raw);
  if (Number.isFinite(seconds) && seconds >= 0) return seconds;
  const date = Date.parse(raw);
  return Number.isNaN(date) ? undefined : Math.max(0, (date - Date.now()) / 1000);
}

function errorName(error: unknown): string {
  if (error instanceof Error) return error.constructor.name || error.name;
  // DOMException (what fetch throws on abort) is not an Error subclass in every runtime.
  if (typeof error === 'object' && error !== null && 'name' in error && typeof error.name === 'string') return error.name;
  return '';
}

/** Turns anything an SDK threw into a {@link ProviderErrorInfo}. `secret` is the key in use. */
export function toProviderError(error: unknown, signal?: AbortSignal, secret?: string): ProviderErrorInfo {
  if (signal?.aborted === true) return { kind: 'aborted', message: 'The request was aborted.' };
  const name = errorName(error);
  const rawMessage = error instanceof Error ? error.message : String(error);
  const message = redact(rawMessage || name || 'Unknown error', secret);
  const isAbort = name === 'AbortError' || name.endsWith('UserAbortError');
  if (isAbort || (error instanceof Error && error.name === 'AbortError')) {
    return { kind: 'aborted', message: 'The request was aborted.' };
  }
  const record = (typeof error === 'object' && error !== null ? error : {}) as Record<string, unknown>;
  const status = typeof record['status'] === 'number' ? record['status'] : undefined;
  if (status !== undefined) {
    const retryAfter = retryAfterSeconds(record['headers']);
    return {
      kind: kindForStatus(status),
      message,
      status,
      ...(retryAfter === undefined ? {} : { retryAfterSeconds: retryAfter }),
    };
  }
  if (name.includes('Timeout')) return { kind: 'timeout', message };
  if (name.includes('Connection') || name === 'TypeError') return { kind: 'connection', message };
  if (name === 'SyntaxError') return { kind: 'protocol', message };
  // The Anthropic SDK raises an APIError without status for an in-stream `error` event;
  // its body carries the API's error type.
  const errorType = typeof record['type'] === 'string' ? record['type'] : undefined;
  if (errorType === 'overloaded_error') return { kind: 'overloaded', message };
  if (errorType === 'rate_limit_error') return { kind: 'rate_limit', message };
  if (errorType === 'api_error') return { kind: 'server', message };
  // The OpenAI SDK does the same for an in-stream `error` event, with the API's `code`.
  const code = typeof record['code'] === 'string' ? record['code'] : undefined;
  if (code === 'rate_limit_exceeded') return { kind: 'rate_limit', message };
  if (code === 'server_error') return { kind: 'server', message };
  return { kind: 'unknown', message };
}
