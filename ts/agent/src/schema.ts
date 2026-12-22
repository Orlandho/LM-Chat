// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Maps one MCP tool definition to each provider's tool format.
 *
 * MCP `inputSchema` is a JSON Schema object (https://modelcontextprotocol.io/specification/2026-07-28/server/tools).
 * The three providers accept JSON Schema for function parameters:
 * - OpenAI Responses API: `{ type: "function", name, description, parameters, strict }`
 *   (https://developers.openai.com/api/docs/guides/function-calling). `strict: false`
 *   because strict mode requires every property in `required` and
 *   `additionalProperties: false`, which arbitrary MCP schemas do not satisfy.
 * - Anthropic Messages API: `{ name, description, input_schema }`
 *   (https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools), plus
 *   `eager_input_streaming: true` so long arguments stream as they are generated; the
 *   agent loop then validates the accumulated JSON itself.
 * - Gemini API: `functionDeclarations[].parametersJsonSchema`, which takes JSON Schema
 *   as-is, instead of `parameters`, which takes the OpenAPI subset
 *   (https://ai.google.dev/gemini-api/docs/function-calling).
 */
import type { FunctionDeclaration } from '@google/genai';
import type { Tool as AnthropicTool } from '@anthropic-ai/sdk/resources/messages';
import type { FunctionTool } from 'openai/resources/responses/responses';
import type { JsonSchema, ToolSpec } from './types.ts';

/** Keys that describe the schema document rather than the arguments. */
const DOCUMENT_KEYS = new Set(['$schema', '$id']);

/**
 * Returns a copy of an MCP input schema that every provider accepts: a top-level
 * `type: "object"` with a `properties` map. Returns `undefined` when the schema
 * describes something other than an object, because no provider accepts that for
 * function arguments.
 */
export function normalizeInputSchema(schema: unknown): JsonSchema | undefined {
  if (schema === undefined || schema === null) return { type: 'object', properties: {} };
  if (typeof schema !== 'object' || Array.isArray(schema)) return undefined;
  const source = schema as Record<string, unknown>;
  const type = source['type'] ?? 'object';
  if (type !== 'object') return undefined;
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(source)) {
    if (!DOCUMENT_KEYS.has(key)) out[key] = value;
  }
  out['type'] = 'object';
  const properties = out['properties'];
  if (properties === undefined || properties === null || typeof properties !== 'object') out['properties'] = {};
  return out;
}

export function toOpenAITool(tool: ToolSpec): FunctionTool {
  return {
    type: 'function',
    name: tool.name,
    description: tool.description,
    parameters: { ...tool.inputSchema },
    strict: false,
  };
}

export function toAnthropicTool(tool: ToolSpec): AnthropicTool {
  return {
    name: tool.name,
    description: tool.description,
    input_schema: { ...tool.inputSchema, type: 'object' },
    eager_input_streaming: true,
  };
}

export function toGeminiDeclaration(tool: ToolSpec): FunctionDeclaration {
  return {
    name: tool.name,
    description: tool.description,
    parametersJsonSchema: { ...tool.inputSchema },
  };
}
