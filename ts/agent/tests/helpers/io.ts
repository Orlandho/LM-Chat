// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { PassThrough, Readable } from 'node:stream';
import { main, type CliIO } from '../../src/cli.ts';

/** A writable stream that keeps everything written to it. */
export class Capture extends PassThrough {
  #text = '';

  constructor() {
    super();
    this.setEncoding('utf8');
    this.on('data', (chunk: string) => {
      this.#text += chunk;
    });
  }

  get text(): string {
    return this.#text;
  }
}

export interface RunResult {
  readonly code: number;
  readonly stdout: string;
  readonly stderr: string;
}

/** Runs the CLI in-process. `stdin` is piped text, or a TTY when `undefined`. */
export async function runCli(
  argv: readonly string[],
  options: Partial<Omit<CliIO, 'argv' | 'stdin' | 'stdout' | 'stderr'>> & { stdin?: string } = {},
): Promise<RunResult> {
  const stdout = new Capture();
  const stderr = new Capture();
  const { stdin, ...rest } = options;
  const input = stdin === undefined ? Object.assign(new PassThrough(), { isTTY: true }) : Readable.from([stdin]);
  const code = await main({ env: {}, ask: null, ...rest, argv, stdin: input, stdout, stderr });
  await new Promise((resolve) => setImmediate(resolve));
  return { code, stdout: stdout.text, stderr: stderr.text };
}
