// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * A scripted `fetch` for the SDKs: it replays recorded-style SSE fixtures in small
 * byte chunks (so JSON lines split across network reads) and records every request.
 * No test reaches the network.
 */
import { readFileSync } from 'node:fs';
import type { FetchLike } from '../../src/types.ts';

export function fixture(path: string): string {
  return readFileSync(new URL(`../fixtures/${path}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
}

export type Reply =
  | { readonly kind: 'sse'; readonly text: string; readonly chunkSize?: number; readonly hang?: boolean }
  | {
      readonly kind: 'json';
      readonly status: number;
      readonly body: unknown;
      readonly headers?: Readonly<Record<string, string>>;
    };

export function sse(path: string, options: { chunkSize?: number; hang?: boolean } = {}): Reply {
  return { kind: 'sse', text: fixture(path), ...options };
}

export function jsonReply(status: number, body: unknown, headers: Record<string, string> = {}): Reply {
  return { kind: 'json', status, body, headers };
}

export interface RecordedRequest {
  readonly url: string;
  readonly method: string;
  readonly headers: Headers;
  readonly body: Record<string, unknown>;
}

function abortError(signal: AbortSignal): unknown {
  return signal.reason ?? new DOMException('This operation was aborted', 'AbortError');
}

function sseBody(reply: Extract<Reply, { kind: 'sse' }>, signal: AbortSignal | undefined): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(reply.text);
  const size = reply.chunkSize ?? 17;
  let offset = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (offset < bytes.length) {
        controller.enqueue(bytes.slice(offset, offset + size));
        offset += size;
        return undefined;
      }
      if (reply.hang !== true || signal === undefined) {
        controller.close();
        return undefined;
      }
      // Keep the connection open until the caller aborts, like a stalled stream.
      return new Promise<void>((resolve) => {
        const fail = (): void => {
          controller.error(abortError(signal));
          resolve();
        };
        if (signal.aborted) fail();
        else signal.addEventListener('abort', fail, { once: true });
      });
    },
  });
}

export class FakeFetch {
  readonly requests: RecordedRequest[] = [];
  readonly #replies: Reply[];

  constructor(replies: readonly Reply[]) {
    this.#replies = [...replies];
  }

  get pending(): number {
    return this.#replies.length;
  }

  readonly fetch: FetchLike = async (input, init) => {
    const signal = init?.signal ?? undefined;
    if (signal?.aborted === true) throw abortError(signal);
    const request = new Request(input, init);
    const text = await request.text();
    this.requests.push({
      url: request.url,
      method: request.method,
      headers: request.headers,
      body: text === '' ? {} : (JSON.parse(text) as Record<string, unknown>),
    });
    const reply = this.#replies.shift();
    if (reply === undefined) throw new Error(`unexpected request to ${request.url}`);
    if (reply.kind === 'json') {
      return new Response(JSON.stringify(reply.body), {
        status: reply.status,
        headers: { 'content-type': 'application/json', ...reply.headers },
      });
    }
    return new Response(sseBody(reply, signal), {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });
  };
}
