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
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple, cast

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
    ids: set[tuple[int, int]]
    """(device, file number) of those that exist."""
    missing: set[str]
    """The path keys of those that were not found, so the files they name are unknown."""
    expressions: set[tuple[str, str]]
    """The variable expressions read from disk and followed, each with its layer's path key."""


_ASSET_TYPES = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
# Not read: the values of attributes, which can be large, a field that has no Python type, and
# the fields that almost every spec has and that name no file.
_SKIPPED_FIELDS = {"default", "timeSamples", "subLayerOffsets"} | {
    "connectionPaths",
    "custom",
    "specifier",
    "targetPaths",
    "typeName",
    "variability",
}


def names_in(layer: Sdf.Layer) -> set[str]:
    """Every file name in ``layer`` as it is in memory, and as it is written there.

    Looks nothing up, on disk or network. ``UsdUtils.ModifyAssetPaths`` finds the same names,
    but it looks for the 100 tiles of each ``<UDIM>`` texture. Neither sees the names in an
    edit of an array (``edit [append @a.png@]``).
    """
    names: set[str] = set()

    def add(value: object) -> None:
        if isinstance(value, Sdf.AssetPath):
            names.add(value.path)
        elif isinstance(value, Sdf.AssetPathArray):
            names.update(asset.path for asset in cast("Iterable[Sdf.AssetPath]", value))
        elif isinstance(value, dict):  # custom data, value clips
            fields = cast("dict[str, object]", value)
            template = fields.get("templateAssetPath")
            if isinstance(template, str):
                names.add(template)
            for item in fields.values():
                add(item)
        elif isinstance(value, Sdf.ReferenceListOp | Sdf.PayloadListOp):
            for items in (
                value.explicitItems,
                value.prependedItems,
                value.appendedItems,
                value.addedItems,
                value.deletedItems,
                value.orderedItems,
            ):
                names.update(item.assetPath for item in items)

    def visit(path: Sdf.Path) -> None:
        spec = layer.GetObjectAtPath(path)
        if spec is None:  # the target of a relationship or connection
            return
        if isinstance(spec, Sdf.AttributeSpec) and spec.typeName in _ASSET_TYPES:
            add(spec.default)
            for time in layer.ListTimeSamplesForPath(path):
                add(layer.QueryTimeSample(path, time))
        for field in spec.ListInfoKeys():
            if field not in _SKIPPED_FIELDS:
                add(spec.GetInfo(field))

    names.update(layer.subLayerPaths)
    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    names.discard("")  # an internal reference
    return names


def list_files(root: str, in_memory: Mapping[str, Iterable[str]] | None = None) -> StageListing:
    """Every file ``root`` names, and every file that the layers ``in_memory`` name.

    Includes what composition does not open: value clips and their manifests, inactive
    prims, variants that are not selected, unloaded payloads, other assets such as
    textures, and files that are missing. A link counts as itself and as what it points to.

    Args:
        root: the file, read from disk.
        in_memory: the paths of the layers a stage has open, each with the names in it as
            they are in memory. The file on disk may have changed and name others now.

    Raises:
        ValueError: a layer exists but could not be opened (another program has it locked, or
            it is not readable), so the files it names are unknown.
        Exception: whatever USD raises for a layer it cannot parse.
    """
    listing = StageListing(set(), set(), set(), set())
    folders: dict[str, str] = {}
    _add_layer(listing, root, folders, is_stage=True)
    for layer, names in (in_memory or {}).items():
        paths = [Ar.SplitPackageRelativePathOuter(layer)[0]]
        for name in names:
            paths += _paths_named(layer, name)
        for path in paths:
            if path_key(path) in listing.keys:
                continue
            exists = os.path.exists(path)
            if exists and _is_layer(path):
                _add_layer(listing, path, folders)
            else:
                _add_file(listing, path, exists, folders)
    return listing


def is_expression(name: str) -> bool:
    """Whether ``name`` is a variable expression: @`"./${N}.usda"`@."""
    return Sdf.VariableExpression.IsExpression(name)


def _paths_named(layer: str, name: str) -> list[str]:
    """The files that ``name``, as written in ``layer``, can stand for. ``beside`` is the first."""
    path = beside(layer, name)
    if path is None:
        return []
    asset = Sdf.Layer.SplitIdentifier(name)[0]
    paths = [path]
    folder, last = os.path.split(path)
    if "#" in last and _is_layer(path) and os.path.isdir(folder):  # a template of value clips
        pattern = re.compile(r"-?\d+".join(map(re.escape, re.split("#+", last))), re.IGNORECASE)
        paths += [os.path.join(folder, file) for file in os.listdir(folder) if pattern.fullmatch(file)]
    if _is_bare(asset) and not os.path.exists(path):
        found = str(Ar.GetResolver().Resolve(asset))  # in a search folder
        paths += [Ar.SplitPackageRelativePathOuter(found)[0]] if found else []
    return paths


def beside(layer: str, name: str) -> str | None:
    """The path of the file ``name`` seen from the folder of ``layer``. Reads no disk.

    None if it is not a file on disk: a URL, or a file inside the package ``layer``.
    """
    # Without file format arguments, and without the place in a package.
    name = Ar.SplitPackageRelativePathOuter(Sdf.Layer.SplitIdentifier(name)[0])[0]
    if not name or "://" in name:
        return None
    in_package = Ar.IsPackageRelativePath(layer) or os.path.splitext(layer)[1].lower() == ".usdz"
    if in_package and not os.path.isabs(name):
        return None
    return os.path.join(os.path.dirname(layer), name)


def _is_bare(name: str) -> bool:
    """Whether USD looks for ``name`` beside the layer and then in its search folders."""
    return not os.path.isabs(name) and not name.startswith(("./", "../", ".\\", "..\\")) and "://" not in name


def _is_layer(path: str) -> bool:
    return Sdf.FileFormat.FindByExtension(path) is not None


def _add_file(listing: StageListing, path: str, found: bool, folders: dict[str, str]) -> None:
    """Add ``path``. ``folders`` is for ``_real_path``."""
    listing.keys.add(path_key(path))
    if not found:
        listing.missing.add(path_key(path))
        if is_remote(path):
            return  # looking for links would contact the host again
    listing.keys.add(path_key(_real_path(path, folders)))
    try:
        status = os.stat(path)
    except OSError:
        return
    if status.st_ino:  # 0 on file systems without file numbers
        listing.ids.add((status.st_dev, status.st_ino))


def _add_layer(listing: StageListing, root: str, folders: dict[str, str], *, is_stage: bool = False) -> None:
    """Add ``root`` and every file it names, directly or not, as they are on disk.

    ``is_stage``: whether ``root`` is the root layer of the stage.
    """
    named: list[tuple[str, str]] = []
    bare: set[str] = set()

    def note(layer: Sdf.Layer, info: UsdUtils.DependencyInfo) -> UsdUtils.DependencyInfo:
        # The dependencies are the files a pattern stands for (UDIM tiles, clip templates).
        for path in info.dependencies or [info.assetPath]:
            asset = Sdf.Layer.SplitIdentifier(path)[0]  # without file format arguments
            name = layer.ComputeAbsolutePath(asset)
            named.append((layer.realPath, name))
            # A bare name that is not beside its layer now may be there later.
            if name and _is_bare(name) and (near := beside(layer.realPath, name)):
                bare.add(near)
        return info

    layers, assets, missing = UsdUtils.ComputeAllDependencies(root, note)
    if path_key(root) not in {path_key(layer.realPath) for layer in layers}:
        raise ValueError(f"{root} could not be opened")
    variables = {name for layer in layers for name in layer.expressionVariables}
    for layer in layers:
        for name in filter(is_expression, names_in(layer)):
            # Under the stage's root, USD used the variables that the stage has. Under another
            # layer, one that is missing here may be defined above it.
            if is_stage or Sdf.VariableExpression(name).Evaluate({}).usedVariables <= variables:
                listing.expressions.add((path_key(layer.realPath), name))
    folder = Path(root).parent
    names = dict.fromkeys([*(layer.realPath for layer in layers), *assets], True)
    names |= dict.fromkeys((name for name in missing if name not in names), False)
    for name, found in names.items():
        if name:
            # "scene.usdz[inner.usda]" is the file scene.usdz.
            path = str(folder / Ar.SplitPackageRelativePathOuter(name)[0])
            _add_file(listing, path, found, folders)
    listed = {path_key(str(folder / name)) for name in names if name}
    for layer, name in named:
        if name and not _is_listed(folder, name, listed):
            raise ValueError(f"{name} (named in {layer}) could not be opened")
    for path in bare:
        if path_key(path) not in listing.keys:
            _add_file(listing, path, False, folders)


def _real_path(path: str, folders: dict[str, str]) -> str:
    """``path`` with links followed. ``folders`` keeps those already resolved.

    ``os.path.realpath`` is slow on Windows, and a scene can have thousands of textures in
    a few folders. A name with ``~`` may be the short form of another (``LONGNA~1.USD``).
    """
    folder, name = os.path.split(path)
    if name in ("", ".", "..") or "~" in name or os.path.islink(path):
        return os.path.realpath(path)
    if folder not in folders:
        folders[folder] = os.path.realpath(folder)
    return os.path.join(folders[folder], name)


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
    """Print the ``StageListing``, or ``{"error"}``, for the file named on the command line.

    Reads ``in_memory`` of ``list_files`` from stdin, as JSON.
    """
    # Ends the process even while USD is blocked on a host, which no Python code could do.
    faulthandler.dump_traceback_later(DEADLINE_SECONDS, exit=True)
    # USD can print to stdout too, so keep the real one for the result.
    output = os.dup(1)
    os.dup2(2, 1)
    try:
        files = list_files(sys.argv[1], json.load(sys.stdin))
        result: dict[str, object] = {name: sorted(values) for name, values in files._asdict().items()}
    except Exception as error:  # pxr raises Tf.ErrorException for a layer it cannot parse
        result = {"error": " ".join(str(error).split())}
    with os.fdopen(output, "w", encoding="ascii") as stream:
        json.dump(result, stream)


if __name__ == "__main__":
    main()
