# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Which files a stage is made of, so that a host never saves over one of them."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import NamedTuple

from pxr import Ar, Usd

from ..domain.errors import SceneError
from . import list_stage_files
from .list_stage_files import DEADLINE_SECONDS, StageListing, is_remote, path_key

_LOG = logging.getLogger(__name__)


class _Version(NamedTuple):
    modified: int
    size: int


class StageFiles:
    """The files an open stage names, whether or not it uses them now.

    Combines the layers the stage has open with a list of everything its root file names,
    made by another process (``list_stage_files``) from the file as it is on disk. The list
    is made again only when it is ``outdated``: if a file that is not open changes later, or
    appears, the files it then names are not known.
    """

    def __init__(self, stage: object, opened_at: int) -> None:
        """Remember ``stage``; ``start`` begins the listing.

        Args:
            stage: the ``pxr.Usd.Stage``.
            opened_at: ``time.time_ns()`` just before it was opened.

        Raises:
            TypeError: ``stage`` is not a ``pxr.Usd.Stage``.
        """
        if not isinstance(stage, Usd.Stage):
            raise TypeError(f"expected a Usd.Stage, got {type(stage).__name__}")
        self._stage = stage
        self.listing: Future[StageListing | SceneError] = Future()
        """Done when the listing ends: with the list, or the error that says why there is none."""
        self._known: StageListing | None = None  # the last list that could be made
        self._opened: dict[str, _Version | None] = {}  # see ``note_open_layers``
        self._lock = threading.Lock()  # so that ``stop`` cannot miss a process that is starting
        self._process: subprocess.Popen[bytes] | None = None
        self._stopped = False
        self.note_open_layers(opened_at)

    def start(self) -> None:
        """Begin listing in the background. ``stop`` must be called before the program ends.

        Call it again only when ``outdated``, in the thread that edits the stage. ``listing``
        is then a new future. What the earlier lists named stays in the new one, so it never
        protects less than they did.
        """
        again = self.listing.done()
        listing = Future[StageListing | SceneError]() if again else self.listing
        listing.set_running_or_notify_cancel()
        arguments = (listing, self._stage.GetRootLayer().realPath, again)
        threading.Thread(target=self._run, args=arguments, name="list-stage-files", daemon=True).start()
        self.listing = listing  # last: if there is no thread, the next call can try again

    @property
    def outdated(self) -> bool:
        """Whether listing again could help: there is no list, or an open layer was missing from disk."""
        return self.listing.done() and (self._known is None or self._missing_layer(self._known) is not None)

    def note_open_layers(self, since: int) -> None:
        """Remember how the files of newly opened layers are on disk.

        A list made later names what those files hold by then, which is what the stage has
        in memory only if nobody has changed them. Call it after anything that can open a
        layer, which includes reading value clips.

        Args:
            since: ``time.time_ns()`` before the new layers were opened. A file saved after
                that may not be what the stage read, so it is remembered as unknown.
        """
        opened: dict[str, _Version | None] = {}
        for path in self._open_layers().values():
            if path in self._opened:
                opened[path] = self._opened[path]
            else:
                version = _version(path)
                opened[path] = version if version is not None and version.modified < since else None
        self._opened = opened  # replaced, not changed: ``_run`` can be reading it

    def stop(self) -> None:
        """End the process that lists the files, if it runs: it would outlive this one."""
        with self._lock:
            self._stopped = True
            if self._process is not None:
                self._process.kill()  # does nothing if it has ended

    def _run(self, listing: Future[StageListing | SceneError], root: str, again: bool) -> None:
        try:
            if again:
                self._check_unchanged()  # not under the lock: a share may not answer, and ``stop`` waits
            with self._lock:
                if self._stopped:
                    raise SceneError("the server is stopping")
                self._process = _start_process(root)
            output, _ = self._process.communicate()
            listed = _read_listing(root, self._process.returncode, output)
            if again:
                self._check_unchanged()  # nor while the process was reading them
            self._known = listed if self._known is None else _merged(self._known, listed)
            listing.set_result(self._known)
        except Exception as error:  # nobody else would see it, and a save must learn of it
            reason = error if isinstance(error, SceneError) else SceneError(f"cannot run the check: {error}")
            if not self._stopped:
                _LOG.warning("cannot save yet, the next save checks again: %s", reason)
            listing.set_result(reason)

    def _check_unchanged(self) -> None:
        """Refuse a new list if an open layer's file may not be the one that the stage read.

        The stage still has what the old file named, and nothing on disk says it any more.
        """
        for path, version in self._opened.items():
            now = _version(path)
            if now is None:
                raise SceneError(f"cannot check whether {path}, which the stage uses, is still the same file")
            if now != version:
                raise SceneError(
                    f"by its date or size, {path} may have changed on disk since the stage read it, so the "
                    "files that the stage has from it cannot be listed. A restart of the server reads it "
                    "again, but loses the unsaved changes"
                )

    def opened(self, target: Path) -> bool:
        """Whether ``target`` is the name of a layer the stage has open. Reads no file."""
        return path_key(str(target)) in self._open_layers()

    def contains(self, target: Path) -> bool:
        """Whether the stage names ``target``, also through a link.

        Compares with the finished list, so a network host is never contacted here,
        unless ``target`` itself is on it.

        Args:
            target: an absolute path without links.

        Raises:
            SceneError: the list is not ready, or could not be made.
        """
        if not self.listing.done():
            raise SceneError(
                "the check of which files the stage uses is still running (many files, or a network "
                "share that does not answer, make it slow). Try again in a moment"
            )
        latest = self.listing.result()
        failure = latest if isinstance(latest, SceneError) else None
        listed = self._known  # an earlier list is still good if no open layer is missing from it
        if listed is None:
            raise SceneError(f"{failure}. Each save checks again") from failure
        open_layers = self._open_layers()
        key = path_key(str(target))
        if key in listed.keys or key in open_layers:
            return True
        missing = self._missing_layer(listed)
        if missing is not None:
            reason = failure or (
                f"cannot list the files the stage depends on: {missing} was missing when they were listed"
            )
            raise SceneError(f"{reason}. Each save checks again") from failure
        identity = _identity(str(target))
        # Once a layer is replaced its number is free, and the next file written can get it. So
        # the number counts only if the layer still has it, or cannot be read to tell.
        same = (path for path, number in listed.ids.items() if number == identity)
        if any(_identity(path) in (identity, None) for path in same):
            return True
        # Layers opened since the list was made: normally none.
        new = [path for name, path in open_layers.items() if name not in listed.keys]
        if not is_remote(str(target)):
            new = [path for path in new if not is_remote(path)]
        return any(
            path_key(os.path.realpath(path)) == key or (identity is not None and _identity(path) == identity)
            for path in new
        )

    def _missing_layer(self, listed: StageListing) -> str | None:
        """An open layer that was missing from disk when ``listed`` was made, if there is one."""
        return next((path for name, path in self._open_layers().items() if name in listed.missing), None)

    def _open_layers(self) -> dict[str, str]:
        paths = [layer.realPath for layer in self._stage.GetUsedLayers(includeClipLayers=True)]
        return {path_key(path): path for path in paths if path}


def _merged(old: StageListing, new: StageListing) -> StageListing:
    """Everything either list names. A file is missing until a list has found it."""
    found = new.keys - new.missing
    # "pack.usdz[inner.usda]" can be missing, but what is found is the file pack.usdz.
    lost = {name for name in old.missing if Ar.SplitPackageRelativePathOuter(name)[0] not in found}
    return StageListing(old.keys | new.keys, {**old.ids, **new.ids}, lost | new.missing)


def _version(layer: str) -> _Version | None:
    """What tells whether the file of ``layer`` was written again. None if it cannot be known."""
    try:
        status = os.stat(Ar.SplitPackageRelativePathOuter(layer)[0])
    except OSError:
        return None
    return _Version(status.st_mtime_ns, status.st_size)


def _identity(path: str) -> tuple[int, int] | None:
    try:
        status = os.stat(path)
    except OSError:
        return None
    return (status.st_dev, status.st_ino) if status.st_ino else None


def _start_process(root: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(  # noqa: S603 - this interpreter and our own script; root is one argument
        # -P: do not import modules from the folder of the script.
        [sys.executable, "-P", list_stage_files.__file__, root],
        stdin=subprocess.DEVNULL,  # not the client's pipe
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _read_listing(root: str, exit_code: int, output: bytes) -> StageListing:
    if exit_code != 0:
        raise SceneError(
            f"cannot list the files {root} depends on: the process that lists them failed or was "
            f"stopped after {DEADLINE_SECONDS} seconds (exit code {exit_code})"
        )
    result = json.loads(output)
    if "error" in result:
        raise SceneError(f"cannot list the files {root} depends on: {result['error']}")
    ids = {path: (device, number) for path, (device, number) in result["ids"].items()}
    return StageListing(set(result["keys"]), ids, set(result["missing"]))
