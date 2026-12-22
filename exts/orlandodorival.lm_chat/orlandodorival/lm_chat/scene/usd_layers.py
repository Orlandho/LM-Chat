# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Which files a stage is made of, so that a host never saves over one of them."""

from __future__ import annotations

from pathlib import Path

from pxr import Ar, Usd, UsdUtils

from ..domain.errors import SceneError


def stage_files(stage: object) -> tuple[Path, ...]:
    """Every file ``stage`` names, as absolute paths, whether or not it is in use now.

    Combines the layers the open stage uses with ``UsdUtils.ComputeAllDependencies`` of
    its root file. The second also finds what composition has not opened: value clips and
    their manifests, inactive prims, variants that are not selected, unloaded payloads,
    and other assets such as textures. Files that are named but missing are included.

    This opens every layer it finds, and reads the root file as it is on disk.

    Raises:
        TypeError: ``stage`` is not a ``pxr.Usd.Stage``.
        SceneError: the files cannot be listed (for example, a layer is damaged).
    """
    if not isinstance(stage, Usd.Stage):
        raise TypeError(f"expected a Usd.Stage, got {type(stage).__name__}")
    root = stage.GetRootLayer().realPath
    used = [layer.realPath for layer in stage.GetUsedLayers(includeClipLayers=True)]
    try:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(root)
    except Exception as error:  # pxr raises Tf.ErrorException for a layer it cannot parse
        reason = " ".join(str(error).split())
        raise SceneError(f"cannot list the files {root} depends on: {reason}") from error
    names = [*used, *(layer.realPath for layer in layers), *assets, *unresolved]
    folder = Path(root).parent
    # "scene.usdz[inner.usda]" is the file scene.usdz.
    files = (Ar.SplitPackageRelativePathOuter(name)[0] for name in names if name)
    return tuple(dict.fromkeys((folder / file).resolve() for file in files))
