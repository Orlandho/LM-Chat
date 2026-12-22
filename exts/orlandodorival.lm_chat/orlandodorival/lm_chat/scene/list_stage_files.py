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
import sys
from pathlib import Path

from pxr import Ar, UsdUtils

DEADLINE_SECONDS = 300


def path_key(path: str) -> str:
    """``path`` in the form used to compare names, links not followed. Reads no disk or network."""
    return os.path.normcase(os.path.abspath(path))


def is_remote(path: str) -> bool:
    r"""Whether ``path`` names a network share (``\\server\share\...``), which only Windows has."""
    return os.path.splitdrive(path)[0].startswith(("//", "\\\\"))


def list_files(root: str) -> tuple[set[str], set[tuple[int, int]]]:
    """Every file ``root`` names, as path keys and as (device, file number) pairs.

    Includes what composition does not open: value clips and their manifests, inactive
    prims, variants that are not selected, unloaded payloads, other assets such as
    textures, and files that are missing. A link counts as itself and as what it points to.

    Raises:
        Exception: whatever USD raises for a layer it cannot read.
    """
    layers, assets, missing = UsdUtils.ComputeAllDependencies(root)
    folder = Path(root).parent
    keys: set[str] = set()
    ids: set[tuple[int, int]] = set()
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
            ids.add((status.st_dev, status.st_ino))
    return keys, ids


def main() -> None:
    """Print ``{"keys", "ids"}`` or ``{"error"}`` for the file named on the command line."""
    # Ends the process even while USD is blocked on a host, which no Python code could do.
    faulthandler.dump_traceback_later(DEADLINE_SECONDS, exit=True)
    # USD can print to stdout too, so keep the real one for the result.
    output = os.dup(1)
    os.dup2(2, 1)
    try:
        keys, ids = list_files(sys.argv[1])
        result: dict[str, object] = {"keys": sorted(keys), "ids": sorted(ids)}
    except Exception as error:  # pxr raises Tf.ErrorException for a layer it cannot parse
        result = {"error": " ".join(str(error).split())}
    with os.fdopen(output, "w", encoding="ascii") as stream:
        json.dump(result, stream)


if __name__ == "__main__":
    main()
