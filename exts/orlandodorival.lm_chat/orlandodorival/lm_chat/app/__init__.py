# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""App layer: settings, chat history and the Kit-free composition of the agent graph.

Depends on domain, providers, scene (the port only), tools and agent; never on
``omni``, ``carb`` or ``pxr``. The Kit extension and the CLI (``cli/``) both build on it.
This ``__init__`` imports nothing, so ``app.settings`` loads without the HTTP stack.
"""
