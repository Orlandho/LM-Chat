# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A USD file opened with usd-core, for hosts without Kit (the CLI, scripted runs).

``UsdFileStage.open`` opens the file in memory. Changes go to the root layer through
``UsdSceneGateway`` and stay in memory: the file on disk changes only through ``save``
(back to the same file) or ``export`` (to another path). ``checkpoint`` and
``restore`` copy the root layer as text, which is how a headless host offers undo.

Each ``UsdFileStage`` has its own root layer, even for a file that is already open in
this process. Sdf caches layers by identifier, so a second ``Usd.Stage.Open`` of the
same path would share the first one's unsaved edits. ``open`` therefore adds a unique
file format argument (``lmchat_session``) to the identifier. The text and crate file
formats ignore that argument, and asset paths in the layer still resolve against the
real file, so references and sublayers next to it keep working.

Limits: only the root layer is edited and written; sublayers and referenced files are
never changed. ``export`` copies asset paths as written, so a relative reference in a
file exported to another folder points at a path relative to that folder.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

from pxr import Sdf, Usd

from ..domain.errors import SceneError, SceneUnavailableError
from .gateway import SceneGateway
from .usd_gateway import UsdSceneGateway

_LOGGER = logging.getLogger(__name__)
SESSION_ARGUMENT = "lmchat_session"


class UsdFileStage:
    """One stage opened from a file, with its gateway, checkpoints and saving."""

    def __init__(self, stage: Usd.Stage, layer: Sdf.Layer, path: Path) -> None:
        self._stage = stage
        self._layer = layer
        self._path = path
        self._gateway = UsdSceneGateway(stage)

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> UsdFileStage:
        """Open ``path`` (``.usda``, ``.usdc``, ``.usd``) in memory, without changing the file.

        Raises:
            SceneUnavailableError: the file does not exist or usd-core cannot open it.
        """
        file = Path(path).expanduser().resolve()
        if not file.is_file():
            raise SceneUnavailableError(f"no such file: {file}")
        try:
            layer = Sdf.Layer.FindOrOpen(str(file), {SESSION_ARGUMENT: uuid.uuid4().hex})
            stage = Usd.Stage.Open(layer) if layer else None
        except Exception as error:  # pxr raises Tf.ErrorException for unreadable files
            _LOGGER.debug("usd-core could not open %s", file, exc_info=True)
            raise SceneUnavailableError(f"usd-core cannot open {file}: {_first_line(error)}") from error
        if not stage:
            raise SceneUnavailableError(f"usd-core cannot open {file}")
        return cls(stage, layer, file)

    @property
    def path(self) -> Path:
        """The file the stage was opened from."""
        return self._path

    @property
    def gateway(self) -> SceneGateway:
        """The typed read and write port over this stage."""
        return self._gateway

    @property
    def usd_stage(self) -> object:
        """The ``pxr.Usd.Stage`` itself, for code that runs against it (``run_python``)."""
        return self._stage

    def checkpoint(self) -> str:
        """The root layer as text, for ``restore``."""
        return self._layer.ExportToString()

    def restore(self, checkpoint: str) -> None:
        """Put the root layer back to ``checkpoint``.

        Raises:
            SceneError: the layer could not be restored.
        """
        try:
            imported = bool(self._layer.ImportFromString(checkpoint))
        except Exception as error:
            raise SceneError(f"could not restore the stage: {_first_line(error)}") from error
        if not imported or self._layer.ExportToString() != checkpoint:
            raise SceneError("could not restore the stage")

    def save(self) -> Path:
        """Write the root layer back to its file and return the file's path.

        Raises:
            SceneError: the file could not be written.
        """
        try:
            saved = self._layer.Save(force=True)
        except Exception as error:
            raise SceneError(f"could not save {self._path}: {_first_line(error)}") from error
        if not saved:
            raise SceneError(f"could not save {self._path}")
        return self._path

    def export(self, path: str | os.PathLike[str]) -> Path:
        """Write the root layer to ``path`` and return its absolute path.

        The file format follows the extension (``.usda`` text, ``.usdc`` crate). The
        stage stays bound to the file it was opened from.

        Raises:
            SceneError: the folder does not exist (it is not created), or the file could
                not be written.
        """
        target = Path(path).expanduser().resolve()
        if not target.parent.is_dir():
            raise SceneError(f"could not write {target}: the folder {target.parent} does not exist")
        try:
            exported = self._layer.Export(str(target))
        except Exception as error:
            raise SceneError(f"could not write {target}: {_first_line(error)}") from error
        if not exported:
            raise SceneError(f"could not write {target}")
        return target


def _first_line(error: Exception) -> str:
    text = str(error).strip()
    return text.splitlines()[0] if text else type(error).__name__
