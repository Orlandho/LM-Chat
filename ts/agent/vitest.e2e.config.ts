// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
import { defineConfig } from 'vitest/config';

/** The built agent against LM-Chat's Python MCP server (`npm run test:e2e`). */
export default defineConfig({
  test: {
    include: ['tests/**/*.e2e.ts'],
    environment: 'node',
    testTimeout: 90_000,
    hookTimeout: 30_000,
  },
});
