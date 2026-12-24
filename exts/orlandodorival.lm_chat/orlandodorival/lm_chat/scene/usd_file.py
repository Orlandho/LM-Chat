# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A USD file opened with usd-core, for hosts without Kit (the CLI, scripted runs).

``UsdFileStage.open`` opens the file in memory. Changes go to the root layer through
``UsdSceneGateway`` and stay in memory: the file on disk changes only through ``save``
(back to the same file) or ``export`` (to another path).

Undo: ``checkpoint`` names the version that the root layer, its sublayers and the session
layer have now, and the edit target; ``restore`` puts them back. ``layer_history`` keeps the
versions: of a change by a scene operation only what it replaced, of any other change the
whole layer as it was. Code that runs against the stage (``run_python``) can also edit a
referenced layer: those are kept only when they hold unsaved edits, and are otherwise put
back by reading their file again.

A checkpoint is an opaque string: compare it or restore it, only. Two are equal when the
stage had the same content, also when it was changed and changed back in between. Hold the
object that ``checkpoint`` returned for as long as it may be restored: its versions are freed
with it, and a plain copy of its text does not hold them. ``undo_bytes`` says how much memory
the checkpoints that are still held take.

Saving: only the root layer is written. ``changed_sublayers`` names the other layers with
edits, so that a host can say those are not saved. A save writes a temporary file next to
the target, in the format the target had (a crate ``.usd`` stays crate), reads it, and then
replaces the target, so a failed save leaves the old file whole. ``save`` refuses when
the file changed on disk since it was opened or last saved, and ``export`` refuses to
write over a sublayer or referenced file of the stage.

Code that runs against the stage can save the root layer itself, with ``Save`` of the layer or of
the stage. USD sends a notice right after it, so that save is known like one of ``save``, whether
the content changed or not and whatever the code does next. When code writes the file in another
way, such as ``Export`` to the same path, ``save`` refuses, as after a change by another program.

Why it reads what it wrote: usd-core (24.05 to 26.11) can write a file that it cannot read. Known
cases are a Python list in ``customLayerData``, and a path expression that has a letter such as ñ or
that is relative and in a variant: USD writes ``"Lamp"`` as ``"/World/Señal/Lamp"`` or
``"/World{v=one}Lamp"``. What a checkpoint keeps is text too, so ``restore`` reads all of it before it
changes a layer.

Each ``UsdFileStage`` has its own root layer, even for a file that is already open in
this process. Sdf caches layers by identifier, so a second ``Usd.Stage.Open`` of the
same path would share the first one's unsaved edits. ``open`` therefore adds a unique
file format argument (``lmchat_session``) to the identifier. The text and crate file
formats ignore that argument, and asset paths in the layer still resolve against the
real file, so references and sublayers next to it keep working.

Limits: sublayers and referenced layers are shared by every stage of this process that
uses them. ``export`` copies asset paths as written, so a relative reference in a file
exported to another folder points at a path relative to that folder.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

from pxr import Sdf, Tf, Usd

from ..domain.errors import SceneError, SceneUnavailableError
from .file_lock import retry_while_locked
from .gateway import SceneGateway
from .layer_history import LayerHistory, UnreadableVersionError, Version, WayBack
from .list_stage_files import is_remote, path_key
from .session_argument import SESSION_ARGUMENT, first_line, without_session_argument
from .usd_gateway import UsdSceneGateway
from .user_path import expand_user

_LOGGER = logging.getLogger(__name__)
_CRATE_MAGIC = b"PXR-USDC"
# Sent after a layer wrote its own file. ``Sdf.Notice`` has no Python class for it.
_LAYER_SAVED = Tf.Type.FindByName("SdfNotice::LayerDidSaveLayerToFile")

_Stamp = tuple[int, int]


class _Checkpoint(str):
    """The text of a checkpoint, with the versions that it needs, so that they are not freed."""

    __slots__ = ("stage", "versions")

    stage: UsdFileStage
    versions: dict[str, Version]

    def __eq__(self, other: object) -> bool:
        if str.__eq__(self, other) is True:  # NotImplemented for what is not a string
            return True
        return isinstance(other, _Checkpoint) and self.stage is other.stage and self.stage.same(self, other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash(_Checkpoint)  # two with another text can be equal


class UsdFileStage:
    """One stage opened from a file, with its gateway, checkpoints and saving."""

    def __init__(
        self, stage: Usd.Stage, layer: Sdf.Layer, path: Path, stamp: _Stamp | None, opened_at: int
    ) -> None:
        self._stage = stage
        self._layer = layer
        self._path = path
        self._stamp = stamp
        self._opened_at = opened_at
        # pxr hands out weak layer handles: these keep edited layers alive if code drops them.
        self._held: dict[str, Sdf.Layer] = {}
        self._histories: dict[str, LayerHistory] = {}
        self._gateway = UsdSceneGateway(stage, self._history(layer))
        # Digest of each local layer as on disk (the session layer: as opened), by identifier.
        self._saved = {item.identifier: self._history(item).digest() for item in self._local_layers()}
        self._save_listener = Tf.Notice.Register(_LAYER_SAVED, self._note_saved, layer)  # a weak reference

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> UsdFileStage:
        """Open ``path`` (``.usda``, ``.usdc``, ``.usd``) in memory, without changing the file.

        Raises:
            SceneUnavailableError: the file does not exist or usd-core cannot open it.
        """
        file = expand_user(path, SceneUnavailableError).resolve()
        if not file.is_file():
            raise SceneUnavailableError(f"no such file: {file}")
        stamp, opened_at = _stamp(file), time.time_ns()
        try:
            layer = Sdf.Layer.FindOrOpen(str(file), {SESSION_ARGUMENT: uuid.uuid4().hex})
            stage = Usd.Stage.Open(layer) if layer else None
            if stage:
                return cls(stage, layer, file, stamp, opened_at)  # a crate file reads its values here
        except Exception as error:  # pxr raises Tf.ErrorException for unreadable files
            _LOGGER.debug("usd-core could not open %s", file, exc_info=True)
            raise SceneUnavailableError(f"usd-core cannot open {file}: {first_line(error)}") from error
        raise SceneUnavailableError(f"usd-core cannot open {file}")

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
        """The ``pxr.Usd.Stage`` itself, for code that runs against it (``run_python``).

        Ask for it again before each run: what the code changes is then looked for in every layer.
        After the first checkpoint, asking also makes each later change keep the whole layer for
        undo (``LayerHistory.distrust``), which is slow for a large one.
        """
        for history in self._histories.values():
            history.distrust()
        return self._stage

    @property
    def opened_at(self) -> int:
        """``time.time_ns()`` just before the stage read its files."""
        return self._opened_at

    # ------------------------------------------------------------------ undo

    def checkpoint(self) -> str:
        """The layers' versions and the edit target, for ``restore`` (an opaque string: hold it)."""
        self._note_layers_saved_by_code()
        layers = {layer.identifier: layer for layer in (*self._local_layers(), *self._edited_other_layers())}
        versions = {name: self._history(layers[name]).version() for name in sorted(layers)}
        numbers = {name: version.number for name, version in versions.items()}
        checkpoint = _Checkpoint(json.dumps({"edit_target": self._edit_target(), "layers": numbers}))
        checkpoint.stage, checkpoint.versions = self, versions
        return checkpoint

    def same(self, first: _Checkpoint, second: _Checkpoint) -> bool:
        """Whether the stage had the same content at two checkpoints with another text."""
        if json.loads(first)["edit_target"] != json.loads(second)["edit_target"]:
            return False
        if first.versions.keys() != second.versions.keys():
            return False
        try:
            return all(
                self._histories[name].same(version, second.versions[name])
                for name, version in first.versions.items()
            )
        except SceneError:
            _LOGGER.warning("cannot compare two checkpoints: taking them as different", exc_info=True)
            return False

    def content_id(self) -> str:
        """Tells what the stage holds now from any other content, without keeping it as a checkpoint does.

        It reads every layer, so it is slow for a large one.
        """
        layers = (*self._local_layers(), *self._edited_other_layers())
        digests = {layer.identifier: self._history(layer).digest() for layer in layers}
        text = json.dumps([self._edit_target(), digests], sort_keys=True)
        return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()

    @property
    def undo_bytes(self) -> int:
        """The memory that the checkpoints still held take, without the working copy of each layer."""
        return sum(history.size for history in self._histories.values())

    def _edit_target(self) -> str | None:
        target = self._stage.GetEditTarget().GetLayer()
        return target.identifier if target else None

    def restore(self, checkpoint: str) -> None:
        """Put the layers and the edit target back to ``checkpoint``.

        Files are not touched: what code wrote to disk itself stays there.

        Raises:
            SceneError: a layer could not be restored.
        """
        self._note_layers_saved_by_code()
        try:
            state = json.loads(checkpoint)
            numbers = cast("dict[str, object]", state["layers"])
            ready = [self._ready_to_restore(identifier, number) for identifier, number in numbers.items()]
            for layer in self._to_read_again(numbers):
                file = Path(layer.realPath)
                if (
                    layer.realPath
                    and file.is_file()
                    and (reason := _failure(lambda file=file: _read_file(file)))
                ):
                    raise SceneError(f"could not restore the stage: USD cannot read {file}: {reason}")
            # So far no layer has changed. The restored root layer decides which others the stage uses.
            for history, way in ready:
                history.restore(way.version, way)
            for layer in self._to_read_again(numbers):
                if not layer.Reload(force=True):
                    name = self._layer_name(layer)
                    raise SceneError(f"could not restore the stage: {name} cannot be read again")
            target = self._find_layer(state["edit_target"] or self._layer.identifier)
            self._stage.SetEditTarget(Usd.EditTarget(target))
        except SceneError:
            raise
        except Exception as error:  # not a checkpoint, or pxr refused
            raise SceneError(f"could not restore the stage: {first_line(error)}") from error

    def _to_read_again(self, kept: Mapping[str, object]) -> list[Sdf.Layer]:
        """The referenced layers with edits that the checkpoint does not hold: their file has the content."""
        return [layer for layer in self._other_layers() if layer.dirty and layer.identifier not in kept]

    def _ready_to_restore(self, identifier: str, number: object) -> tuple[LayerHistory, WayBack]:
        """The history of a layer, and all that it needs to restore version ``number``. Changes nothing."""
        # By the name from then: code can give a layer another identifier.
        history = self._histories.get(identifier) or self._history(self._find_layer(identifier))
        version = history.find(number)
        if version is None:
            name = without_session_argument(identifier)
            raise SceneError(f"could not restore the stage: that version of layer {name} is no longer kept")
        try:
            return history, history.way_back(version)
        except UnreadableVersionError as error:
            name = self._layer_name(self._held[identifier])
            raise SceneError(
                f"could not restore the stage: USD cannot read what {name} held: {error.reason}"
            ) from error

    def _find_layer(self, identifier: str) -> Sdf.Layer:
        layer = self._held.get(identifier) or Sdf.Layer.FindOrOpen(identifier)
        if not layer:
            name = without_session_argument(identifier)
            raise SceneError(f"could not restore the stage: layer {name} is gone")
        return layer

    # ------------------------------------------------------------------ changes

    @property
    def changed(self) -> bool:
        """True when the root layer differs from its file (as opened, or as last saved)."""
        self._note_layers_saved_by_code()
        return self._history(self._layer).digest() != self._saved[self._layer.identifier]

    @property
    def changed_sublayers(self) -> tuple[str, ...]:
        """The other layers with edits that are only in memory: file paths, or ``session layer``.

        ``save`` and ``export`` do not write them.
        """
        self._note_layers_saved_by_code()
        names: list[str] = []
        for layer in self._local_layers():
            if layer == self._layer or not (layer.dirty or layer.anonymous):
                continue
            if self._history(layer).digest() != self._saved.get(layer.identifier):
                names.append(self._layer_name(layer))
        names.extend(self._layer_name(layer) for layer in self._other_layers() if layer.dirty)
        return tuple(sorted(names))

    def _layer_name(self, layer: Sdf.Layer) -> str:
        if layer == self._stage.GetSessionLayer():
            return "session layer"
        return str(Path(layer.realPath)) if layer.realPath else layer.identifier

    def _local_layers(self) -> list[Sdf.Layer]:
        return list(self._stage.GetLayerStack(includeSessionLayers=True))

    def _other_layers(self) -> list[Sdf.Layer]:
        """Layers the stage uses through references and payloads."""
        local = {layer.identifier for layer in self._local_layers()}
        return [layer for layer in self._stage.GetUsedLayers() if layer.identifier not in local]

    def _edited_other_layers(self) -> list[Sdf.Layer]:
        return [layer for layer in self._other_layers() if layer.dirty or layer.anonymous]

    def _history(self, layer: Sdf.Layer) -> LayerHistory:
        """The versions of ``layer``, which is held from now on."""
        name = layer.identifier
        if name not in self._histories:
            self._held[name] = Sdf.Layer.FindOrOpen(name) or layer
            self._histories[name] = LayerHistory(self._held[name])
        return self._histories[name]

    def _note_saved(self, _notice: object, _sender: object) -> None:
        """The root layer has just written a file: when it is its own, that is what the file holds now."""
        if _same_file(Path(self._layer.realPath), self._path):
            self._stamp = _stamp(self._path)
            self._saved[self._layer.identifier] = self._history(self._layer).digest(read_again=True)

    def _note_layers_saved_by_code(self) -> None:
        """A file layer without unsaved edits equals its file: code may have saved it itself."""
        for layer in self._local_layers():
            if layer.dirty or layer.anonymous:
                continue
            digest = self._history(layer).digest()
            if digest == self._saved.get(layer.identifier):
                continue
            self._saved[layer.identifier] = digest
            if layer.identifier == self._layer.identifier:
                self._stamp = _stamp(self._path)

    # ------------------------------------------------------------------ saving

    def save(self) -> Path:
        """Write the root layer back to its file, in the file's format, and return its path.

        Raises:
            SceneError: the file changed on disk since it was opened or last saved, or it
                could not be written.
        """
        self._note_layers_saved_by_code()
        if _stamp(self._path) != self._stamp:
            raise SceneError(
                f"could not save {self._path}: the file changed on disk since it was opened; "
                "save to another file to keep both versions"
            )
        if not self.changed:
            return self._path  # the file already holds the root layer; keep its formatting
        keeps_format = self._path.suffix.lower() == ".usd"  # .usd may hold either format
        self._write(self._path, {"format": _usd_format(self._path)} if keeps_format else {})
        # A crate layer reads values from its file on demand, so it must follow the new file.
        try:
            reloaded = self._layer.Reload(force=True)
        except Exception as error:
            raise SceneError(
                f"saved {self._path}, but could not read it again: {first_line(error)}"
            ) from error
        if not reloaded:
            raise SceneError(f"saved {self._path}, but could not read it again")
        self._stamp = _stamp(self._path)
        self._saved[self._layer.identifier] = self._history(self._layer).digest()
        return self._path

    def export(self, path: str | os.PathLike[str]) -> Path:
        """Write the root layer to ``path`` and return its absolute path.

        The file format follows the extension (``.usda`` text, ``.usdc`` crate). The
        stage stays bound to the file it was opened from; exporting to that file is
        ``save``. Any other existing file is overwritten: a host that wants to protect
        it checks first.

        Raises:
            SceneError: the folder does not exist (it is not created), the target is
                another file the stage is made of, or the file could not be written.
        """
        target = expand_user(path, SceneError).resolve()
        if not target.parent.is_dir():
            raise SceneError(f"could not write {target}: the folder {target.parent} does not exist")
        if _same_file(target, self._path):
            return self.save()
        layers = self._stage.GetUsedLayers(includeClipLayers=True)
        paths = [layer.realPath for layer in layers if layer.realPath]
        # A layer on a network share is compared by name only, because its host may not answer
        # now. A target on a share is compared with all: one share can have several names.
        near = paths if is_remote(str(target)) else [path for path in paths if not is_remote(path)]
        if path_key(str(target)) in {path_key(path) for path in paths} or (
            target.exists() and any(_same_file(target, Path(path)) for path in near)
        ):
            raise SceneError(f"could not write {target}: the stage uses that file as a sublayer or reference")
        self._write(target, {})
        return target

    def _write(self, target: Path, arguments: dict[str, str]) -> None:
        """Write the root layer to a temporary file, then put it in the place of ``target``."""
        if target.is_dir():
            raise SceneError(f"could not write {target}: it is a folder")
        if target.exists() and not os.access(target, os.W_OK):
            raise SceneError(f"could not write {target}: the file is read-only")
        temporary = target.with_name(f".{target.stem}.{uuid.uuid4().hex}{target.suffix}")
        try:
            if not self._layer.Export(str(temporary), args=arguments):
                raise SceneError(f"could not write {target}")
            if reason := _failure(lambda: _read_file(temporary)):
                raise SceneError(
                    f"could not write {target}: USD cannot read what it would hold, "
                    f"so no file changed: {reason}"
                )
            if target.exists():
                shutil.copymode(target, temporary)
            retry_while_locked(lambda: temporary.replace(target))
        except SceneError:
            raise
        except Exception as error:
            raise SceneError(f"could not write {target}: {first_line(error)}") from error
        finally:
            with contextlib.suppress(OSError):  # it must not hide why the write failed
                retry_while_locked(lambda: temporary.unlink(missing_ok=True))


def _failure(read: Callable[[], bool]) -> str | None:
    """Why ``read`` fails; None when it does not."""
    try:
        return None if read() else "USD gives no reason"
    except Exception as error:
        return first_line(error)


def _read_file(path: Path) -> bool:
    """Read all of ``path``. No layer stays open: Windows does not replace a file that is in use."""
    layer = Sdf.Layer.OpenAsAnonymous(str(path))
    return bool(layer) and bool(layer.ExportToString())  # a crate file reads its values only here


def _stamp(path: Path) -> _Stamp | None:
    """What changes when the file is written: modification time and size; None without a file."""
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_mtime_ns, status.st_size


def _usd_format(path: Path) -> str:
    """The format inside a ``.usd`` file: ``usdc`` (crate) or ``usda`` (text)."""
    with path.open("rb") as file:
        return "usdc" if file.read(len(_CRATE_MAGIC)) == _CRATE_MAGIC else "usda"


def _same_file(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except OSError:  # one of them does not exist
        return first == second
