# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Orlando Dorival

"""
LM-Chat™: Autonomous Spatial AI Assistant & Neural Copilot for NVIDIA Omniverse.
"""

__version__ = "1.2.0"

try:
    from .extension import *
except (ImportError, ModuleNotFoundError):
    try:
        from extension import *
    except (ImportError, ModuleNotFoundError):
        pass


def some_public_function(x: int) -> int:
    return x ** 4
