// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0

// C0 controls except tab and newline, DEL, and C1 controls (0x9b is a one-byte CSI).
// eslint-disable-next-line no-control-regex -- matching control characters is the point
const CONTROL_CHARS = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g;

/**
 * Escapes terminal control characters (ANSI escape sequences, carriage returns) in text
 * that came from a model or a tool, so it cannot move the cursor, rewrite earlier lines
 * or change the terminal's state. Tabs and newlines are kept.
 */
export function safeForTerminal(text: string): string {
  return text.replace(CONTROL_CHARS, (char) => `\\u${char.charCodeAt(0).toString(16).padStart(4, '0')}`);
}
