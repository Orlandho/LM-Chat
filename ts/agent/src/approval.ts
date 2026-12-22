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
 * The question shows the whole call, with hidden characters escaped, so a model cannot
 * hide or rewrite what is being approved. A call too long to review is denied, never cut.
 */
import { createInterface } from 'node:readline/promises';
import type { Approver, ApprovalRequest } from './loop.ts';
import { revealHidden } from './terminal.ts';

/** Longest arguments, as shown, that a person is asked to review. */
export const MAX_REVIEW_CHARS = 20_000;

/** Same text as the Python core, for when nobody could answer. */
export const NOT_ASKED_TEXT =
  'Denied automatically: this session does not allow the call, and the user was not asked. ' +
  'The tool call was not executed. Do not retry it.';

/** Resolves to the answer, or to `undefined` when the person could not answer. */
export type Ask = (question: string, signal: AbortSignal) => Promise<string | undefined>;

export interface ApprovalPolicyOptions {
  readonly approveAll: boolean;
  /** Asks the person; `undefined` when there is no terminal to ask on. */
  readonly ask?: Ask;
}

/** The question for a call, or `undefined` when its arguments are too long to review. */
export function formatApprovalQuestion(request: ApprovalRequest): string | undefined {
  const args = revealHidden(JSON.stringify(request.arguments));
  if (args.length > MAX_REVIEW_CHARS) return undefined;
  const name = revealHidden(request.tool.name);
  const effect = request.tool.destructive === false ? 'changes state' : 'may change or delete data';
  // The name comes again at the end: long arguments scroll the first line away.
  return `Tool ${name} (${effect}) with arguments:\n${args}\nAllow ${name}? [y/N] `;
}

export function createApprovalPolicy(options: ApprovalPolicyOptions): Approver {
  return async (request, signal) => {
    // The loop does not ask for read-only tools; the check keeps the policy safe on its own.
    if (request.tool.readOnly) return true;
    if (options.approveAll) return true;
    if (options.ask === undefined) return NOT_ASKED_TEXT;
    const question = formatApprovalQuestion(request);
    if (question === undefined) {
      return `Denied: the arguments are too long to review (over ${String(MAX_REVIEW_CHARS)} characters). Send a shorter call.`;
    }
    const answer = await options.ask(question, signal);
    if (answer === undefined) return NOT_ASKED_TEXT;
    return /^\s*y(es)?\s*$/i.test(answer);
  };
}

interface TerminalInput extends NodeJS.ReadableStream {
  readonly isTTY?: boolean;
  readonly readableEnded?: boolean;
  readonly destroyed?: boolean;
}

/**
 * Returns an `Ask` bound to the terminal, or `undefined` when `input` is not a TTY.
 * An input that ends, fails or is destroyed answers `undefined` (a denial). Readline takes Ctrl+C
 * while it is reading, so the process gets no SIGINT; `onInterrupt` is called instead.
 */
export function terminalAsk(
  input: TerminalInput,
  output: NodeJS.WritableStream,
  onInterrupt: () => void = () => undefined,
): Ask | undefined {
  if (input.isTTY !== true) return undefined;
  let failed = false;
  // Stays for the whole session: an error between two questions would be uncaught.
  input.on('error', (error: Error) => {
    if (failed) return;
    failed = true;
    output.write(`\n[terminal input failed: ${revealHidden(error.message)}; calls that need approval are denied]\n`);
  });
  return async (question, signal) => {
    if (failed || input.readableEnded === true || input.destroyed === true) return undefined;
    // Only the last line is the readline prompt, which is redrawn while typing.
    const split = question.lastIndexOf('\n') + 1;
    output.write(question.slice(0, split));
    const rl = createInterface({ input, output, terminal: true });
    // Readline closes when the input ends, but does not notice that it was destroyed.
    const closeInterface = (): void => {
      rl.close();
    };
    input.once('close', closeInterface);
    // Readline re-emits an input error on itself, where it would be uncaught.
    rl.on('error', closeInterface);
    const closed = new Promise<undefined>((resolve) => {
      rl.once('close', () => {
        resolve(undefined);
      });
    });
    rl.once('SIGINT', () => {
      onInterrupt();
      rl.close();
    });
    try {
      return await Promise.race([rl.question(question.slice(split), { signal }), closed]);
    } finally {
      input.removeListener('close', closeInterface);
      rl.close();
    }
  };
}
