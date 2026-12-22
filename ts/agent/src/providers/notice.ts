// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import type { ChatRequest } from '../types.ts';

/**
 * The system instructions with the request's notice at the end, for the APIs whose system
 * instructions belong to one request: OpenAI (`instructions`) and Gemini (`systemInstruction`).
 */
export function systemWithNotice(request: ChatRequest): string | undefined {
  if (request.notice === undefined) return request.system;
  return request.system === undefined ? request.notice : `${request.system}\n\n${request.notice}`;
}
