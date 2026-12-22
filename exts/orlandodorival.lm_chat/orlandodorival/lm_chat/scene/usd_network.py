# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Tell asset paths that lead to another machine from local ones, without touching either.

Looking up a path on an unreachable host blocks the calling thread (Kit's main thread)
for many seconds, and opens a connection to a host that a scene file chose. So the layer
reads in ``usd_read`` ask ``NetworkPaths`` first and never look such a path up. What the
stage already has open is matched by name instead.

A drive letter mapped to a network share, or a link in a local folder, is not
recognised: nothing in the path shows it. Neither is a search folder set with
``Ar.DefaultResolver.SetDefaultSearchPath()``, which has no getter.

Pure pxr: no omni imports. Owner: work piece (b), scene.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable
from typing import Any, cast

from pxr import Sdf, Usd

from .list_stage_files import on_local_device

# \\host and //host with any mix of slashes, \??\UNC\host, and scheme:// (or scheme:/) for
# any scheme of two letters or more. "file:C:/x" and "file:/C:/x" are local files.
_NAMES_HOST = re.compile(
    r"^\s*(?:[/\\]{2}|[/\\]\?\?[/\\]|(?!file:/?[A-Za-z]:)[A-Za-z][A-Za-z0-9+.\-]+:[/\\])", re.IGNORECASE
)
_DRIVE = re.compile(r"^[A-Za-z]:")
# A path that starts like this is not a search path: relative to its layer, absolute
# (POSIX, UNC or a drive), or with a URI scheme (omniverse://, file:, anon:).
_NOT_A_SEARCH_PATH = re.compile(r"^(?:\.{1,2}[/\\]|[/\\]|[A-Za-z][A-Za-z0-9+.\-]*:)")
_HOST_ROOT = re.compile(r"^\s*((?:[A-Za-z][A-Za-z0-9+.\-]+:)?)/+([^/]*)")
_FORMAT_ARGS = ":SDF_FORMAT_ARGS:"


def names_host(path: str) -> bool:
    r"""Whether ``path`` itself names another machine: a UNC path or any ``scheme://`` path.

    ``\\?\C:\...`` is a local disk (``on_local_device``).
    """
    return _NAMES_HOST.match(path) is not None and not on_local_device(path.lstrip())


def is_search_path(path: str) -> bool:
    """Whether ``path`` is bare (``OmniPBR.mdl``, ``lib/a.usd``), so the resolver searches for it."""
    # A file name before ":SDF_FORMAT_ARGS:" would look like a URI scheme.
    return _NOT_A_SEARCH_PATH.match(path.partition(_FORMAT_ARGS)[0]) is None


class NetworkPaths:
    """Which paths of one stage lead to another machine, and which of those it has open.

    ``search_paths`` are folders the resolver searches besides those of the stage's
    resolver context and ``PXR_AR_DEFAULT_SEARCH_PATH``. Nothing here calls the resolver
    for a path that leads to another machine.
    """

    def __init__(self, stage: Usd.Stage, search_paths: Iterable[str] = ()) -> None:
        self._stage = stage
        self._cwd = names_host(os.getcwd())
        folders = [
            *search_paths,
            *_context_search_paths(stage),
            *os.environ.get("PXR_AR_DEFAULT_SEARCH_PATH", "").split(os.pathsep),
        ]
        self._search = self._cwd or any(names_host(folder) for folder in folders)
        self._open: dict[str, Sdf.Layer] = {}
        for layer in stage.GetUsedLayers():
            for name in _layer_names(layer):
                self._open.setdefault(_key(name), layer)
        self._muted = {_key(str(name)) for name in stage.GetMutedLayers()}

    def leads_to_host(self, layer: Sdf.Layer, path: str) -> bool:
        """Whether looking up ``path``, authored in ``layer``, may contact another machine."""
        return self.is_on_host(layer, path) or self.searches_host(path)

    def is_on_host(self, layer: Sdf.Layer, path: str) -> bool:
        """Whether ``path`` names a host, or is relative to a layer that is on one."""
        if Sdf.Layer.IsAnonymousLayerIdentifier(path):
            return False
        if names_host(path):
            return True
        if _DRIVE.match(path):
            return False
        if _host_location(layer):
            return True
        # Rooted paths, and the relative ones of a layer with no file, start at the working folder.
        return self._cwd and (path.startswith(("/", "\\")) or bool(layer.anonymous))

    def searches_host(self, path: str) -> bool:
        """Whether ``path`` is bare and one of the folders it is searched in is on a host."""
        return self._search and is_search_path(path)

    def open_layer(self, layer: Sdf.Layer, path: str) -> Sdf.Layer | None:
        """The layer the stage has open for ``path``, matched by name; None when there is none."""
        return next((self._open[key] for key in self._keys(layer, path) if key in self._open), None)

    def is_muted(self, layer: Sdf.Layer, path: str) -> bool:
        """Whether the stage mutes the layer ``path`` (authored in ``layer``) names."""
        if not self._muted:
            return False
        if self.leads_to_host(layer, path):
            return not self._muted.isdisjoint(self._keys(layer, path))
        return bool(self._stage.IsLayerMuted(str(layer.ComputeAbsolutePath(path))))

    def anchored(self, layer: Sdf.Layer, path: str) -> str:
        """``path`` joined to the location of ``layer`` as text, for a path that leads to a host."""
        location = _host_location(layer).partition(_FORMAT_ARGS)[0].replace("\\", "/")
        if names_host(path) or _DRIVE.match(path) or not location:
            return path
        relative = path.replace("\\", "/")
        root = _HOST_ROOT.match(location)
        if relative.startswith("/") and root:
            return root.group(0) + relative
        return _key(f"{location.rpartition('/')[0]}/{relative}")

    def _keys(self, layer: Sdf.Layer, path: str) -> list[str]:
        keys = [_key(self.anchored(layer, path))]
        if is_search_path(path):
            keys.append(_key(path))
            if not layer.anonymous and not _host_location(layer):
                keys.append(_key(str(layer.ComputeAbsolutePath(f"./{path}"))))
        return keys


def _layer_names(layer: Sdf.Layer) -> tuple[str, ...]:
    """The identifier of ``layer`` and, when it has one, the location it was read from."""
    return tuple(name for name in (str(layer.identifier), str(layer.realPath)) if name)


def _host_location(layer: Sdf.Layer) -> str:
    """The name of ``layer`` that is on another machine, or "" when it is local."""
    return next((name for name in _layer_names(layer) if names_host(name)), "")


def _context_search_paths(stage: Usd.Stage) -> list[str]:
    """Search folders of the stage's resolver context, for contexts that list them.

    Kit's ``OmniUsdResolverContext`` has no Python type, so reading it raises TypeError;
    the Kit gateway passes that resolver's folders as ``search_paths``.
    """
    try:
        contexts = cast("list[Any]", stage.GetPathResolverContext().Get())
    except TypeError:
        return []
    folders: list[str] = []
    for context in contexts:
        if hasattr(context, "GetSearchPath"):
            folders.extend(map(str, context.GetSearchPath()))
    return folders


def _key(path: str) -> str:
    """``path`` in one spelling: forward slashes, no ``.``/``..``, format arguments sorted as USD does."""
    file_path, separator, arguments = path.replace("\\", "/").partition(_FORMAT_ARGS)
    root = _HOST_ROOT.match(file_path) if names_host(file_path) else None
    if root is None:
        text = posixpath.normpath(file_path)
    else:
        inside = file_path[root.end() :].lstrip("/")
        text = f"{root.group(1)}//{root.group(2)}{posixpath.normpath('/' + inside)}"
    return text + separator + "&".join(sorted(arguments.split("&")))
