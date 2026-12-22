// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Preload (`node --import`) that makes a piped stdin count as a terminal, so a test can
 * answer the approval question of the real command without a pseudo-terminal.
 */
Object.defineProperty(process.stdin, 'isTTY', { value: true });
