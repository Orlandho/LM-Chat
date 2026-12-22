// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Stdio transports whose `close()` waits until the server has ended and, on Windows, also
 * ends the server's child processes.
 *
 * On Windows a command such as `npx` is a `.cmd` file, so the process the SDK starts is
 * `cmd.exe` and the server is its child. The SDK's `close()` ends stdin and, two seconds
 * later, kills only `cmd.exe`; a server that ignores the end of stdin would survive. Here
 * stdin is ended first and, if the process is still running after the same two seconds,
 * its tree is ended by pid with `taskkill`. The SDK's `close()` runs only after that,
 * because once the parent is gone `taskkill` can no longer find the children.
 *
 * Limit: the SDK probes the protocol version on a short-lived second process that it
 * does not expose. A server behind a `.cmd` that ignores the end of stdin can leave that
 * one running.
 */
import { ChildProcess, execFile } from 'node:child_process';
import { join } from 'node:path';
import { StdioClientTransport, type StdioServerParameters } from '@modelcontextprotocol/client/stdio';

/** How long a server may take to exit once its stdin is closed (the SDK's own value). */
const GRACE_MS = 2000;

function exitsInTime(child: ChildProcess): Promise<boolean> {
  if (child.exitCode !== null) return Promise.resolve(true);
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      resolve(false);
    }, GRACE_MS);
    child.once('exit', () => {
      clearTimeout(timer);
      resolve(true);
    });
  });
}

function killTree(pid: number): Promise<void> {
  const taskkill = join(process.env['SystemRoot'] ?? 'C:\\Windows', 'System32', 'taskkill.exe');
  return new Promise((resolve) => {
    // On failure (the process has just ended, for example) the SDK's close() still runs.
    execFile(taskkill, ['/PID', String(pid), '/T', '/F'], { windowsHide: true }, () => {
      resolve();
    });
  });
}

export function createStdioTransport(params: StdioServerParameters): StdioClientTransport {
  // Not a subclass: the SDK probes on a separate process only for its own class.
  const transport = new StdioClientTransport(params);
  const sdkClose = transport.close.bind(transport);
  const closeTree = async (): Promise<void> => {
    // The SDK keeps the process private. If a later version renames the field, this is
    // skipped and its close() behaves as usual.
    const child: unknown = process.platform === 'win32' ? Reflect.get(transport, '_process') : undefined;
    if (child instanceof ChildProcess && child.pid !== undefined) {
      child.stdin?.end();
      if (!(await exitsInTime(child))) await killTree(child.pid);
    }
    await sdkClose();
  };
  // Concurrent calls share one run, so each caller waits until the server has ended (the
  // SDK's own second call returns at once). A later call runs again, because an abort can
  // close the transport just before the SDK starts its process.
  let closing: Promise<void> | undefined;
  transport.close = () => {
    closing ??= closeTree().finally(() => {
      closing = undefined;
    });
    return closing;
  };
  return transport;
}
