// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Approval policy for tool calls.
 *
 * - A tool the server declared read-only (`readOnlyHint: true`) runs without asking.
 * - Any other tool, including one with no `readOnlyHint`, needs approval:
 *   `--approve-all` approves it; otherwise, on an
 *   interactive terminal the person is asked y/N; without a terminal the call is denied.
 *
 * The question shows the tool and its arguments with terminal control characters
 * escaped, so a model cannot hide or rewrite what is being approved.
 */
import { createInterface } from 'node:readline/promises';
import type { Approver, ApprovalRequest } from './loop.ts';
import { safeForTerminal } from './terminal.ts';

const PREVIEW_MAX = 4000;

export type Ask = (question: string, signal: AbortSignal) => Promise<string>;

export interface ApprovalPolicyOptions {
  readonly approveAll: boolean;
  /** Asks the person; `undefined` when there is no terminal to ask on. */
  readonly ask?: Ask;
}

export function formatApprovalQuestion(request: ApprovalRequest): string {
  let args = JSON.stringify(request.arguments);
  if (args.length > PREVIEW_MAX) args = `${args.slice(0, PREVIEW_MAX)}…`;
  const effect = request.tool.destructive === false ? 'changes state' : 'may change or delete data';
  return `Allow ${safeForTerminal(request.tool.name)} (${effect}) ${safeForTerminal(args)}? [y/N] `;
}

export function createApprovalPolicy(options: ApprovalPolicyOptions): Approver {
  return async (request, signal) => {
    // The loop does not ask for read-only tools; the check keeps the policy safe on its own.
    if (request.tool.readOnly) return true;
    if (options.approveAll) return true;
    if (options.ask === undefined) return false;
    const answer = await options.ask(formatApprovalQuestion(request), signal);
    return /^\s*y(es)?\s*$/i.test(answer);
  };
}

interface TerminalInput extends NodeJS.ReadableStream {
  readonly isTTY?: boolean;
}

/** Returns an `Ask` bound to the terminal, or `undefined` when `input` is not a TTY. */
export function terminalAsk(input: TerminalInput, output: NodeJS.WritableStream): Ask | undefined {
  if (input.isTTY !== true) return undefined;
  return async (question, signal) => {
    const rl = createInterface({ input, output, terminal: true });
    try {
      return await rl.question(question, { signal });
    } finally {
      rl.close();
    }
  };
}
