# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A small program that lists every file a USD file names, and prints them as JSON.

``usd_layers`` runs it in a process of its own, because the listing contacts every network
share the scene names (about 20 seconds for each one that does not answer), and USD holds
Python's lock meanwhile: in a thread it would still freeze the caller. A separate process
also cannot race with edits to the open stage.

It is run by path, so it imports nothing from this package.
"""

from __future__ import annotations

import faulthandler
import json
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

from pxr import Ar, Sdf, UsdUtils

DEADLINE_SECONDS = 300

# \\?\C:\..., \\.\C:\... and \\?\Volume{...}\...: they start like a share but name a local
# disk. Not with "..", which can climb out of the drive: //?/C:/../UNC/host is a share.
_LOCAL_DEVICE = re.compile(
    r"[/\\]{2}[?.][/\\](?P<drive>[A-Za-z]:|Volume\{[^/\\]*\})(?=[/\\])(?!.*[/\\]\.\.(?:[/\\]|$))",
    re.IGNORECASE | re.DOTALL,
)


def on_local_device(path: str) -> bool:
    r"""Whether ``path`` names a local disk with a ``\\?\`` or ``\\.\`` prefix."""
    return _LOCAL_DEVICE.match(path) is not None


def path_key(path: str) -> str:
    r"""``path`` in the form used to compare names, links not followed. Reads no disk or network.

    ``\\?\C:\a.usda`` and ``C:\a.usda`` give the same key.
    """
    device = _LOCAL_DEVICE.match(path)
    if device and device["drive"].endswith(":"):
        path = path[device.start("drive") :]
    return os.path.normcase(os.path.abspath(path))


def is_remote(path: str) -> bool:
    r"""Whether ``path`` names a network share (``\\server\share\...``), which only Windows has."""
    return os.path.splitdrive(path)[0].startswith(("//", "\\\\")) and not on_local_device(path)


class StageListing(NamedTuple):
    """The files a USD file names."""

    keys: set[str]
    """Their path keys, also those of ``missing``."""
    ids: dict[str, tuple[int, int]]
    """The path of each one that exists, and its device and file number."""
    missing: set[str]
    """The path keys of those that were not found, so the files they name are unknown."""


def list_files(root: str) -> StageListing:
    """Every file ``root`` names.

    Includes what composition does not open: value clips and their manifests, inactive
    prims, variants that are not selected, unloaded payloads, other assets such as
    textures, and files that are missing. A link counts as itself and as what it points to.

    Raises:
        ValueError: a layer exists but could not be opened (another program has it locked, or
            it is not readable), so the files it names are unknown.
        Exception: whatever USD raises for a layer it cannot parse.
    """
    # As when the stage was opened: a bare name (@part.usda@) is also looked for beside ``root``.
    with Ar.ResolverContextBinder(Ar.GetResolver().CreateDefaultContextForAsset(root)):
        return _list_files(root)


def _list_files(root: str) -> StageListing:
    named: list[tuple[str, str]] = []

    def note(layer: Sdf.Layer, info: UsdUtils.DependencyInfo) -> UsdUtils.DependencyInfo:
        # The dependencies are the files a pattern stands for (UDIM tiles, clip templates).
        for path in info.dependencies or [info.assetPath]:
            asset = Sdf.Layer.SplitIdentifier(path)[0]  # without file format arguments
            named.append((layer.realPath, layer.ComputeAbsolutePath(asset)))
        return info

    layers, assets, missing = UsdUtils.ComputeAllDependencies(root, note)
    if path_key(root) not in {path_key(layer.realPath) for layer in layers}:
        raise ValueError(f"{root} could not be opened")
    folder = Path(root).parent
    keys: set[str] = set()
    ids: dict[str, tuple[int, int]] = {}
    names = dict.fromkeys([*(layer.realPath for layer in layers), *assets], True)
    names |= dict.fromkeys((name for name in missing if name not in names), False)
    for name, found in names.items():
        if not name:
            continue
        # "scene.usdz[inner.usda]" is the file scene.usdz.
        path = str(folder / Ar.SplitPackageRelativePathOuter(name)[0])
        keys.add(path_key(path))
        if not found and is_remote(path):
            continue  # looking for links would contact the host again
        keys.add(path_key(os.path.realpath(path)))
        try:
            status = os.stat(path)
        except OSError:
            continue
        if status.st_ino:  # 0 on file systems without file numbers
            ids[path] = (status.st_dev, status.st_ino)
    listed = {path_key(str(folder / name)) for name in names if name}
    for layer, name in named:
        if name and not _is_listed(folder, name, listed):
            raise ValueError(f"{name} (named in {layer}) could not be opened")
    not_found = {path_key(str(folder / name)) for name, found in names.items() if name and not found}
    return StageListing(keys, ids, not_found)


def _is_listed(folder: Path, name: str, listed: set[str]) -> bool:
    """Whether the file ``name``, as a layer names it, is one of ``listed``.

    USD only prints a warning for a layer that exists but does not open: the layer is then
    in none of the results of ``ComputeAllDependencies``.
    """
    if path_key(str(folder / name)) in listed:
        return True
    # A bare name can be found in a search folder. Only names not matched above get here,
    # so a host that did not answer is not asked again.
    resolved = str(Ar.GetResolver().Resolve(name))
    return path_key(str(folder / resolved)) in listed if resolved else False


def main() -> None:
    """Print the ``StageListing``, or ``{"error"}``, for the file named on the command line."""
    # Ends the process even while USD is blocked on a host, which no Python code could do.
    faulthandler.dump_traceback_later(DEADLINE_SECONDS, exit=True)
    # USD can print to stdout too, so keep the real one for the result.
    output = os.dup(1)
    os.dup2(2, 1)
    try:
        files = list_files(sys.argv[1])
        result: dict[str, object] = {
            "keys": sorted(files.keys),
            "ids": files.ids,
            "missing": sorted(files.missing),
        }
    except Exception as error:  # pxr raises Tf.ErrorException for a layer it cannot parse
        try:
            text = str(error)
        except UnicodeDecodeError as cut:  # USD 26.11 can cut its message in the middle of a letter
            text = cut.object.decode("utf-8", "replace")
        result = {"error": " ".join(text.split())}
    with os.fdopen(output, "w", encoding="ascii") as stream:
        json.dump(result, stream)


if __name__ == "__main__":
    main()
