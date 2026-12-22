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

from pxr import Usd

from ..domain.errors import SceneError
from . import list_stage_files
from .list_stage_files import (
    DEADLINE_SECONDS,
    StageListing,
    beside,
    is_expression,
    is_remote,
    names_in,
    path_key,
)
from .usd_read import evaluate, expression_variables

_LOG = logging.getLogger(__name__)


class StageFiles:
    """The files an open stage names, whether or not it uses them now.

    Combines the layers the stage has open with a list of everything that its root file, as
    it is on disk, and its open layers, as they are in memory, name. Another process makes
    the list (``list_stage_files``). It is made again only when it is ``outdated``: if a file
    that is not open changes later, or appears, the files it then names are not known. What
    the open layers name is read from memory again for every comparison.
    """

    def __init__(self, stage: object) -> None:
        """Remember ``stage``; ``start`` begins the listing.

        Raises:
            TypeError: ``stage`` is not a ``pxr.Usd.Stage``.
        """
        if not isinstance(stage, Usd.Stage):
            raise TypeError(f"expected a Usd.Stage, got {type(stage).__name__}")
        self._stage = stage
        self.listing: Future[StageListing | SceneError] = Future()
        """Done when the listing ends: with the list, or the error that says why there is none."""
        self._known: StageListing | None = None  # the last list that could be made
        self._in_memory: dict[str, set[str]] = {}  # each layer ever open, and the names in it
        self._named: dict[str, str] = {}  # the files those names stand for, by path key
        self._uncertain: set[tuple[str, str]] = set()  # as ``StageListing.expressions``
        self._lock = threading.Lock()  # so that ``stop`` cannot miss a process that is starting
        self._process: subprocess.Popen[bytes] | None = None
        self._stopped = False

    def start(self) -> None:
        """Begin listing in the background. ``stop`` must be called before the program ends.

        Call it again only when ``outdated``, in the thread that edits the stage. ``listing``
        is then a new future. What the earlier lists named stays in the new one, so it never
        protects less than they did.
        """
        if self.listing.done():
            self.listing = Future()
        self._collect()
        in_memory = json.dumps({path: list(names) for path, names in self._in_memory.items()}).encode()
        root = self._stage.GetRootLayer().realPath
        self.listing.set_running_or_notify_cancel()
        threading.Thread(
            target=self._run, args=(root, in_memory), name="list-stage-files", daemon=True
        ).start()

    @property
    def outdated(self) -> bool:
        """Whether listing again could help: there is no list, or it lacks files.

        Those can be the files of an open layer, or a name that an edit added.
        """
        if not self.listing.done():
            return False
        listed = self.listing.result()
        if isinstance(listed, SceneError):
            return True
        self._collect()
        return self._why_incomplete(listed) is not None

    def _collect(self) -> None:
        """Add the names that the open layers have in memory now. Reads no disk or network."""
        variables = expression_variables(self._stage)
        stack = self._stage.GetLayerStack()
        for layer in self._stage.GetUsedLayers(includeClipLayers=True):
            path = layer.realPath
            if not path:
                continue
            known = self._in_memory.setdefault(path, set())
            for name in names_in(layer) - known:
                file: str | None = name
                if is_expression(name):
                    file, portable = evaluate(name, variables)
                    if layer not in stack and not (portable and file):
                        # It can depend on the variables of a layer that references this one.
                        self._uncertain.add((path_key(path), name))
                        file = evaluate(name, {**layer.expressionVariables, **variables}).path
                if file and file not in known:
                    known.add(file)
                    if near := beside(path, file):
                        self._named[path_key(near)] = near

    def stop(self) -> None:
        """End the process that lists the files, if it runs: it would outlive this one."""
        with self._lock:
            self._stopped = True
            if self._process is not None:
                self._process.kill()  # does nothing if it has ended

    def _run(self, root: str, in_memory: bytes) -> None:
        try:
            with self._lock:
                if self._stopped:
                    raise SceneError("the server is stopping")
                self._process = _start_process(root)
            output, _ = self._process.communicate(in_memory)
            listed = _read_listing(root, self._process.returncode, output)
            self._known = listed if self._known is None else _merged(self._known, listed)
            self.listing.set_result(self._known)
        except Exception as error:  # nobody else would see it, and a save must learn of it
            reason = error if isinstance(error, SceneError) else SceneError(f"cannot run the check: {error}")
            if not self._stopped:
                _LOG.warning("cannot save yet, the next save checks again: %s", reason)
            self.listing.set_result(reason)

    def opened(self, target: Path) -> bool:
        """Whether ``target`` is the name of a layer the stage has open. Reads no file."""
        return path_key(str(target)) in self._open_layers()

    def contains(self, target: Path) -> bool:
        """Whether the stage names ``target``, also through a link.

        Compares with the names in memory and with the finished list, so a network host is
        never contacted here, unless ``target`` itself is on it.

        Args:
            target: an absolute path without links.

        Raises:
            SceneError: the list is not ready, could not be made, or lacks files.
        """
        self._collect()
        open_layers = self._open_layers()
        key = path_key(str(target))
        if key in self._named or key in open_layers:
            return True
        if not self.listing.done():
            raise SceneError(
                "the check of which files the stage uses is still running (many files, or a network "
                "share that does not answer, make it slow). Try again in a moment"
            )
        listed = self.listing.result()
        if isinstance(listed, SceneError):
            raise SceneError(f"{listed}. Once that is solved, try again: each save checks again") from listed
        if key in listed.keys:
            return True
        reason = self._why_incomplete(listed)
        if reason is not None:
            raise SceneError(f"cannot list the files the stage depends on: {reason}: each save checks again")
        identity = _identity(str(target))
        if identity is not None and identity in listed.ids:
            return True
        # Layers opened since the list was made: normally none.
        new = [path for name, path in open_layers.items() if name not in listed.keys]
        if not is_remote(str(target)):
            new = [path for path in new if not is_remote(path)]
        return any(
            path_key(os.path.realpath(path)) == key or (identity is not None and _identity(path) == identity)
            for path in new
        )

    def _why_incomplete(self, listed: StageListing) -> str | None:
        """What ``listed`` lacks, of what the last ``_collect`` found, and what to do. None if nothing."""
        for key, path in self._open_layers().items():
            if key in listed.missing:
                return (
                    f"it uses {path}, which was missing when they were listed. Once the file is there, "
                    "try again"
                )
        unlisted = next((path for key, path in self._named.items() if key not in listed.keys), None)
        if unlisted is not None:
            return f"it names {unlisted} since they were listed. Try again in a moment"
        for layer, name in self._uncertain - listed.expressions:
            return (
                f"{layer} was saved by another program after the stage opened it, and the stage still has "
                f"the name {name} from it, which depends on variables. Put the old file back and try again"
            )
        return None

    def _open_layers(self) -> dict[str, str]:
        paths = [layer.realPath for layer in self._stage.GetUsedLayers(includeClipLayers=True)]
        return {path_key(path): path for path in paths if path}


def _merged(old: StageListing, new: StageListing) -> StageListing:
    """Everything either list names. A file is missing until a list has found it."""
    found = new.keys - new.missing
    return StageListing(
        old.keys | new.keys,
        old.ids | new.ids,
        (old.missing - found) | new.missing,
        old.expressions | new.expressions,
    )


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
        stdin=subprocess.PIPE,  # for what is in memory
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
    ids = {(device, number) for device, number in result["ids"]}
    expressions = {(layer, name) for layer, name in result["expressions"]}
    return StageListing(set(result["keys"]), ids, set(result["missing"]), expressions)
