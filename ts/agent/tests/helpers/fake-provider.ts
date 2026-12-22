// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * A local HTTP server that speaks the streaming formats of the three providers and
 * follows a script instead of running a model. The agent reaches it through the base URL
 * variables that the official SDKs read, so nothing in the agent changes.
 *
 * Each request gets the step after the tool results it already carries, so one server
 * can serve any number of turns.
 *
 * Run it by itself to try the agent against LM-Chat's MCP server without a key:
 *
 *   node tests/helpers/fake-provider.ts [port]
 */
import { createServer, type IncomingMessage } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { ProviderName } from '../../src/types.ts';

export type Step = { readonly tool: string; readonly args: Record<string, unknown> } | { readonly text: string };

type Json = Record<string, unknown>;

export interface ProviderRequest {
  readonly provider: ProviderName;
  readonly body: Json;
  /** Names of the tools offered to the model. */
  readonly tools: readonly string[];
}

export interface FakeProvider {
  readonly url: string;
  readonly requests: readonly ProviderRequest[];
  close(): Promise<void>;
}

const list = (value: unknown): Json[] => (Array.isArray(value) ? (value as Json[]) : []);

function sse(events: readonly Json[], named: boolean): string {
  return events
    .map((event) => `${named ? `event: ${String(event['type'])}\n` : ''}data: ${JSON.stringify(event)}\n\n`)
    .join('');
}

/** Splits text in two, so arguments and answers always arrive in more than one delta. */
function halves(text: string): string[] {
  const middle = Math.ceil(text.length / 2);
  return [text.slice(0, middle), text.slice(middle)].filter((part) => part !== '');
}

interface Protocol {
  readonly path: RegExp;
  readonly tools: (body: Json) => string[];
  readonly results: (body: Json) => number;
  readonly reply: (step: Step, position: number) => string;
}

const PROTOCOLS: Readonly<Record<ProviderName, Protocol>> = {
  openai: {
    path: /^\/v1\/responses$/,
    tools: (body) => list(body['tools']).map((tool) => String(tool['name'])),
    results: (body) => list(body['input']).filter((item) => item['type'] === 'function_call_output').length,
    reply: (step, position) => {
      const id = `item_${String(position)}`;
      const deltas = (type: string, text: string): Json[] =>
        halves(text).map((delta) => ({ type, item_id: id, output_index: 0, content_index: 0, delta }));
      let started: Json;
      let item: Json;
      let middle: Json[];
      if ('tool' in step) {
        const args = JSON.stringify(step.args);
        started = { id, type: 'function_call', call_id: `call_${String(position)}`, name: step.tool, arguments: '' };
        item = { ...started, status: 'completed', arguments: args };
        middle = deltas('response.function_call_arguments.delta', args);
      } else {
        started = { id, type: 'message', role: 'assistant', content: [] };
        item = { ...started, status: 'completed', content: [{ type: 'output_text', text: step.text, annotations: [] }] };
        middle = deltas('response.output_text.delta', step.text);
      }
      const usage = {
        input_tokens: 10,
        input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
        output_tokens: 5,
        output_tokens_details: { reasoning_tokens: 0 },
        total_tokens: 15,
      };
      const response = { id: `resp_${String(position)}`, object: 'response', status: 'completed', output: [item], usage };
      const events: Json[] = [
        { type: 'response.output_item.added', output_index: 0, item: started },
        ...middle,
        { type: 'response.output_item.done', output_index: 0, item },
        { type: 'response.completed', response },
      ];
      return sse(events.map((event, index) => ({ ...event, sequence_number: index })), true);
    },
  },
  anthropic: {
    path: /^\/v1\/messages$/,
    tools: (body) => list(body['tools']).map((tool) => String(tool['name'])),
    results: (body) =>
      list(body['messages'])
        .flatMap((message) => list(message['content']))
        .filter((block) => block['type'] === 'tool_result').length,
    reply: (step, position) => {
      const isTool = 'tool' in step;
      const block = isTool
        ? { type: 'tool_use', id: `toolu_${String(position)}`, name: step.tool, input: {} }
        : { type: 'text', text: '' };
      const deltas = isTool
        ? halves(JSON.stringify(step.args)).map((part) => ({ type: 'input_json_delta', partial_json: part }))
        : halves(step.text).map((text) => ({ type: 'text_delta', text }));
      const message = {
        id: `msg_${String(position)}`,
        type: 'message',
        role: 'assistant',
        model: 'fake',
        content: [],
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 10, output_tokens: 1 },
      };
      return sse(
        [
          { type: 'message_start', message },
          { type: 'content_block_start', index: 0, content_block: block },
          ...deltas.map((delta) => ({ type: 'content_block_delta', index: 0, delta })),
          { type: 'content_block_stop', index: 0 },
          {
            type: 'message_delta',
            delta: { stop_reason: isTool ? 'tool_use' : 'end_turn', stop_sequence: null },
            usage: { output_tokens: 5 },
          },
          { type: 'message_stop' },
        ],
        true,
      );
    },
  },
  gemini: {
    path: /^\/v1(?:beta)?\/models\/[^/]+:streamGenerateContent$/,
    tools: (body) =>
      list(body['tools'])
        .flatMap((tool) => list(tool['functionDeclarations']))
        .map((declaration) => String(declaration['name'])),
    results: (body) =>
      list(body['contents'])
        .flatMap((content) => list(content['parts']))
        .filter((part) => 'functionResponse' in part).length,
    reply: (step, position) => {
      const parts =
        'tool' in step
          ? [{ functionCall: { id: `fc_${String(position)}`, name: step.tool, args: step.args } }]
          : halves(step.text).map((text) => ({ text }));
      return sse(
        parts.map((part, index) => ({
          candidates: [
            {
              index: 0,
              content: { role: 'model', parts: [part] },
              ...(index === parts.length - 1 ? { finishReason: 'STOP' } : {}),
            },
          ],
          usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 },
        })),
        false,
      );
    },
  },
};

async function readJson(request: IncomingMessage): Promise<Json> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  return JSON.parse(Buffer.concat(chunks).toString('utf8')) as Json;
}

export async function startFakeProvider(steps: readonly Step[], port = 0): Promise<FakeProvider> {
  const requests: ProviderRequest[] = [];
  const server = createServer((request, response) => {
    const path = new URL(request.url ?? '/', 'http://localhost').pathname;
    const match = Object.entries(PROTOCOLS).find(([, protocol]) => protocol.path.test(path));
    if (request.method !== 'POST' || match === undefined) {
      response.writeHead(404, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ error: { message: `the fake provider has no ${path}` } }));
      return;
    }
    const [name, protocol] = match;
    readJson(request).then(
      (body) => {
        requests.push({ provider: name as ProviderName, body, tools: protocol.tools(body) });
        const position = protocol.results(body);
        const step = steps[position] ?? { text: 'The script has no more steps.' };
        response.writeHead(200, { 'content-type': 'text/event-stream' });
        response.end(protocol.reply(step, position));
      },
      (error: unknown) => {
        response.writeHead(400, { 'content-type': 'application/json' });
        response.end(JSON.stringify({ error: { message: String(error) } }));
      },
    );
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', resolve);
  });
  return {
    url: `http://127.0.0.1:${String((server.address() as AddressInfo).port)}`,
    requests,
    close: () =>
      new Promise((resolve) => {
        server.close(() => {
          resolve();
        });
        server.closeAllConnections();
      }),
  };
}

/** Variables that send each SDK to `url`. The key is a placeholder. */
export function fakeProviderEnv(provider: ProviderName, url: string): Record<string, string> {
  switch (provider) {
    case 'openai':
      return { OPENAI_API_KEY: 'fake', OPENAI_BASE_URL: `${url}/v1` };
    case 'anthropic':
      return { ANTHROPIC_API_KEY: 'fake', ANTHROPIC_BASE_URL: url };
    case 'gemini':
      return { GEMINI_API_KEY: 'fake', GOOGLE_GEMINI_BASE_URL: url };
  }
}

/** The script of the README walkthrough, on examples/stages/gemini_industrial_cell.usda. */
export const DEMO_STEPS: readonly Step[] = [
  { tool: 'mcp__lm-chat__find_prims', args: { type_name: 'Cube' } },
  {
    tool: 'mcp__lm-chat__apply_scene_ops',
    args: {
      ops: [
        { action: 'create_prim', path: '/World/Crate', prim_type: 'Cube' },
        { action: 'set_transform', path: '/World/Crate', translate: [2, 1, 0.5] },
        { action: 'bind_material', path: '/World/Crate', material_path: '/World/Materials/AlertOrange' },
      ],
    },
  },
  { tool: 'mcp__lm-chat__save_stage', args: {} },
  { text: 'Scripted answer: the script asked for a crate at /World/Crate and for the stage to be saved.' },
];

if (import.meta.main) {
  const provider = await startFakeProvider(DEMO_STEPS, Number(process.argv[2] ?? 8787));
  console.log(`Fake provider (scripted, no model) on ${provider.url}. Press Ctrl+C to stop.`);
}
