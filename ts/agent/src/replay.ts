// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Tool arguments, as text from the model and as they go back to a provider in the history.
 *
 * The stored messages keep what the model wrote, which can be broken: cut off by the output
 * limit, or not JSON at all. A server that parses the history refuses such a call (LM Studio
 * was seen answering HTTP 500), so requests carry empty arguments for it instead, and the
 * call's error result tells the model what it had sent. The Python core does the same.
 */

/** Parses tool arguments. Returns the object, or the reason it is not one. */
export function parseArguments(json: string): Record<string, unknown> | string {
  if (json.trim() === '') return {};
  let value: unknown;
  try {
    value = JSON.parse(json);
  } catch {
    return 'the arguments are not valid JSON';
  }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return 'the arguments must be a JSON object';
  }
  return value as Record<string, unknown>;
}

/** The arguments for a request as an object: empty when they are not one. */
export function replayArguments(json: string): Record<string, unknown> {
  const parsed = parseArguments(json);
  return typeof parsed === 'string' ? {} : parsed;
}

/** The same as text: exactly what the model wrote whenever that is a JSON object. */
export function replayArgumentsJson(json: string): string {
  return json.trim() === '' || typeof parseArguments(json) === 'string' ? '{}' : json;
}
