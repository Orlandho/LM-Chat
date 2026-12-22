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
from .list_stage_files import DEADLINE_SECONDS, StageListing, is_remote, path_key

_LOG = logging.getLogger(__name__)


class StageFiles:
    """The files an open stage names, whether or not it uses them now.

    Combines the layers the stage has open with a list of everything its root file names,
    made once by another process (``list_stage_files``) from the file as it is on disk.
    The list is not updated: if a file that is not open changes later, or appears, the
    files it then names are not known.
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
        self._lock = threading.Lock()  # so that ``stop`` cannot miss a process that is starting
        self._process: subprocess.Popen[bytes] | None = None
        self._stopped = False

    def start(self) -> None:
        """Begin listing in the background. Call it once, and ``stop`` before the program ends."""
        root = self._stage.GetRootLayer().realPath
        self.listing.set_running_or_notify_cancel()
        threading.Thread(target=self._run, args=(root,), name="list-stage-files", daemon=True).start()

    def stop(self) -> None:
        """End the process that lists the files, if it runs: it would outlive this one."""
        with self._lock:
            self._stopped = True
            if self._process is not None:
                self._process.kill()  # does nothing if it has ended

    def _run(self, root: str) -> None:
        try:
            with self._lock:
                if self._stopped:
                    raise SceneError("the server is stopping")
                self._process = _start_process(root)
            output, _ = self._process.communicate()
            self.listing.set_result(_read_listing(root, self._process.returncode, output))
        except Exception as error:  # nobody else would see it, and a save must learn of it
            reason = error if isinstance(error, SceneError) else SceneError(f"cannot run the check: {error}")
            if not self._stopped:
                _LOG.warning("saving is off: %s", reason)
            self.listing.set_result(reason)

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
                "still listing the files the stage uses (a network share that does not answer makes "
                "this slow); nothing was saved, try again in a moment"
            )
        listed = self.listing.result()
        if isinstance(listed, SceneError):
            raise SceneError(f"{listed}. Restart the server to check again") from listed
        open_layers = self._open_layers()
        key = path_key(str(target))
        if key in listed.keys or key in open_layers:
            return True
        for name, path in open_layers.items():
            if name in listed.missing:
                raise SceneError(
                    f"cannot list the files the stage depends on: {path} was missing when they were "
                    "listed. Restart the server to check again"
                )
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

    def _open_layers(self) -> dict[str, str]:
        paths = [layer.realPath for layer in self._stage.GetUsedLayers(includeClipLayers=True)]
        return {path_key(path): path for path in paths if path}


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
    ids = {(device, number) for device, number in result["ids"]}
    return StageListing(set(result["keys"]), ids, set(result["missing"]))
