# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Which files a stage is made of, so that a host never saves over one of them."""

from __future__ import annotations

from pathlib import Path

from pxr import Usd


def layer_files(stage: object) -> tuple[Path, ...]:
    """The files of every layer ``stage`` uses, as absolute paths.

    Covers the root layer, its sublayers, and the layers brought in by references and
    loaded payloads. In-memory layers have no file and are left out, and so are files
    reached only through a variant that is not selected.

    Raises:
        TypeError: ``stage`` is not a ``pxr.Usd.Stage``.
    """
    if not isinstance(stage, Usd.Stage):
        raise TypeError(f"expected a Usd.Stage, got {type(stage).__name__}")
    real_paths = [layer.realPath for layer in stage.GetUsedLayers(includeClipLayers=True)]
    return tuple(Path(path).resolve() for path in real_paths if path)
