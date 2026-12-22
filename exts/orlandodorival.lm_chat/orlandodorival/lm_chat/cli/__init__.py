# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Command-line host: the LM-Chat agent on a USD file, without NVIDIA Omniverse Kit.

``python -m orlandodorival.lm_chat.cli --stage scene.usda``. The CLI supplies what Kit
supplies to the extension: a usd-core scene gateway (``scene.usd_file``), a terminal
approval gate, and no Python executor unless ``--enable-run-python`` is given.
``app.compose.build_services`` builds the rest, exactly as for the Kit window.

Modules:
    session          the headless API (``open_stage``, ``open_session``,
                     ``StageSession``) that scripted runs import without argparse;
    console          the REPL, scripted prompts, commands, Ctrl-C and saving;
    terminal         line reader, ``TerminalApprovalGate``, text cleaning;
    output           text and JSON-lines output;
    python_executor  ``run_python`` in this process (off by default);
    options, main    the command line.

Depends on domain, providers, scene, tools, agent and app; never on ``omni`` or
``carb``, and it reaches ``pxr`` only through ``scene``, lazily, when a stage is
opened. This ``__init__`` imports nothing.
"""
