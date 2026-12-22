// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/** Public API of the package. */
export * from './types.ts';
export * from './loop.ts';
export * from './mcp.ts';
export * from './approval.ts';
export * from './schema.ts';
export { redact, toProviderError } from './providers/errors.ts';
export {
  API_KEY_ENV,
  DEFAULT_MODELS,
  PROVIDER_NAMES,
  apiKeyFromEnv,
  createProvider,
  isProviderName,
  AnthropicProvider,
  GeminiProvider,
  OpenAIProvider,
  type CreateProviderOptions,
} from './providers/index.ts';
export { main, type CliIO } from './cli.ts';
