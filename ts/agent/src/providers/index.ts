// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Provider factory, default models and API key lookup.
 *
 * Default models are each vendor's current low-cost model with function calling:
 * - OpenAI `gpt-6-luna`: https://developers.openai.com/api/docs/models/gpt-6-luna
 * - Anthropic `claude-haiku-5-5`: https://platform.claude.com/docs/en/about-claude/models/overview
 * - Gemini `gemini-3.5-flash-lite`: https://ai.google.dev/gemini-api/docs/models
 */
import type { ChatProvider, FetchLike, ProviderName } from '../types.ts';
import { AnthropicProvider } from './anthropic.ts';
import { GeminiProvider } from './gemini.ts';
import { OpenAIProvider } from './openai.ts';

export const PROVIDER_NAMES: readonly ProviderName[] = ['openai', 'anthropic', 'gemini'];

export const DEFAULT_MODELS: Readonly<Record<ProviderName, string>> = {
  openai: 'gpt-6-luna',
  anthropic: 'claude-haiku-5-5',
  gemini: 'gemini-3.5-flash-lite',
};

/** Environment variables holding each provider's key, in lookup order. */
export const API_KEY_ENV: Readonly<Record<ProviderName, readonly string[]>> = {
  openai: ['OPENAI_API_KEY'],
  anthropic: ['ANTHROPIC_API_KEY'],
  gemini: ['GEMINI_API_KEY', 'GOOGLE_API_KEY'],
};

export function isProviderName(value: string): value is ProviderName {
  return (PROVIDER_NAMES as readonly string[]).includes(value);
}

/** Returns the first non-empty key for the provider, or `undefined`. */
export function apiKeyFromEnv(provider: ProviderName, env: Readonly<Record<string, string | undefined>>): string | undefined {
  for (const name of API_KEY_ENV[provider]) {
    const value = env[name]?.trim();
    if (value !== undefined && value !== '') return value;
  }
  return undefined;
}

export interface CreateProviderOptions {
  readonly apiKey: string;
  readonly model?: string;
  readonly fetch?: FetchLike;
  readonly maxRetries?: number;
  readonly baseURL?: string;
}

export function createProvider(name: ProviderName, options: CreateProviderOptions): ChatProvider {
  const resolved = { ...options, model: options.model ?? DEFAULT_MODELS[name] };
  switch (name) {
    case 'openai':
      return new OpenAIProvider(resolved);
    case 'anthropic':
      return new AnthropicProvider(resolved);
    case 'gemini':
      return new GeminiProvider(resolved);
  }
}

export { AnthropicProvider, GeminiProvider, OpenAIProvider };
