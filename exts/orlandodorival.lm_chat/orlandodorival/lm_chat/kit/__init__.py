# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit layer: composition root, omni.ui window and Kit adapters.

The only layer that imports ``omni`` or ``carb``. It does not import ``pxr``; it uses
``scene`` helpers for pxr values. This ``__init__`` imports nothing, so the pure
modules here (``settings``, ``history_store``) are testable without Kit.

At cutover ``config/extension.toml`` lists two python modules: ``...kit.extension``
(the single IExt) and ``...kit`` (so omni.kit.test finds ``...kit.tests``).
"""
