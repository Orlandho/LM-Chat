# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""MCP server host: LM-Chat's scene tools on a USD file, for any MCP client.

``python -m orlandodorival.lm_chat.mcp_server --stage scene.usda`` serves the same typed
scene tools the agent uses (``tools.scene_tools.make_scene_tools``) over stdio. There is
no model and no agent loop here: the MCP client brings both, and asks its user before
each call.

Modules:
    server     the MCP handlers: listing, calling, undo and saving;
    main       the command line and the stdio transport.

This is the only layer that imports the MCP Python SDK (package ``mcp``), an optional
extra. The Kit extension neither needs nor imports it. This ``__init__`` imports nothing.
Of ``app``, only ``main`` imports something, and only ``app.settings_file``: the handlers
know nothing of the settings, so no message of a client reaches them.
"""
