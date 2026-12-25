# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The versions of one USD layer, for undo: each one keeps only what the next change replaced.

``LayerHistory`` holds one full copy of the layer, in memory. The copy always has the content
that the layer had when the history last looked, so the history can tell what a change replaced
after the change was made. A ``Version`` is one content of the layer. The newest one is in the
layer itself. Every older one that somebody still holds has a ``_Patch``: what to put back into
the version after it. A version that nobody holds is freed with its patch.

``restore`` walks from the current version to the wanted one, puts each patch into the copy, and
gives the layer the content of the copy. On the way it turns each patch around, so the versions
it leaves can be restored too, in any order and more than once.

There are two kinds of patch:

- The scene operations say where they edit (``Edits``), so ``commit`` keeps those specs only.
  Moving one prim takes well under a millisecond and a few hundred bytes, whatever the size of
  the layer. ``commit`` also gets what USD itself reports as changed (``StageReport``), and
  checks the paths that ``Edits`` does not name. If one of them did change, it records nothing.
- Any other change, such as one by ``run_python``, is found the next time that the history looks:
  USD sends a notice for each change of a layer, and the history counts them. The patch is then
  the whole text that the layer had. This is slow for a large layer, and always right. Once such
  code ran, the operations after it are kept this way too: it may have left something behind that
  edits the layer, or that holds back the notices.

A patch is compressed text, so its size is known (``Version.size``). The text of a layer is also
what tells two versions apart (``same``).

Limits: a change that sends no notice is not seen until ``distrust`` is called. ``UsdFileStage``
calls it each time it gives its stage to other code. USD reads the large arrays of a crate file
from the file on demand, also for the copy: a program that writes into that file in place, and not
to a new file that takes its name, changes them in the layer and in what undo puts back. USD takes
0 and -0 for the same value, and two layer offsets closer than 0.000001: undo may leave either.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import logging
import sys
import weakref
import zlib
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pxr import Sdf, Tf

from ..domain.errors import SceneError
from .session_argument import first_line

_LOGGER = logging.getLogger(__name__)
_ROOT = Sdf.Path.absoluteRootPath
# A crate layer takes the content of another layer, or of a text, several times faster than a text layer.
_COPY_NAME = "lmchat-undo.usdc"
# With more places than this, a whole copy is made: it is faster than so many small ones.
_MAX_PLACES = 1_000


class Edits:
    """Where a batch of operations may have changed a layer.

    To name too much is safe. To name too little is not.
    """

    def __init__(self) -> None:
        self.prims: dict[Sdf.Path, set[str]] = {}
        self.subtrees: set[Sdf.Path] = set()

    def prim(self, path: Sdf.Path | str, *properties: str) -> None:
        """The prim at ``path``: its metadata, and each property whose name starts with one of ``properties``.

        The prim and its parents may have no spec before: USD adds them.
        """
        self.prims.setdefault(Sdf.Path(path), set()).update(properties)

    def subtree(self, path: Sdf.Path | str) -> None:
        """The prim at ``path`` with all that is below it: it was created, deleted or moved."""
        self.subtrees.add(Sdf.Path(path))

    def add(self, other: Edits) -> None:
        """All the places of ``other`` too."""
        for path, starts in other.prims.items():
            self.prim(path, *starts)
        self.subtrees |= other.subtrees


class StageReport:
    """What USD says that changed on the stage. A listener for ``Usd.Notice.ObjectsChanged``."""

    def __init__(self) -> None:
        self.notices = 0
        self.paths: set[Sdf.Path] = set()

    def __call__(self, notice: Any, _sender: object) -> None:  # noqa: ANN401 - a pxr notice
        """Take one notice."""
        self.notices += 1
        self.paths.update(notice.GetResyncedPaths())
        self.paths.update(notice.GetChangedInfoOnlyPaths())


@dataclass(frozen=True, slots=True)
class _Regions:
    """The parts of a layer that a patch covers. No subtree is below another one."""

    own: tuple[Sdf.Path, ...]  # prims, variants and the layer itself: their fields, not their children
    subtrees: tuple[Sdf.Path, ...]  # prims and properties, with everything below them


@dataclass(frozen=True, slots=True)
class _Patch:
    data: bytes  # compressed: the text of the whole layer, or the JSON that ``_capture`` makes
    whole: bool

    @property
    def size(self) -> int:
        return sys.getsizeof(self.data) + sys.getsizeof(self)


@dataclass(frozen=True, slots=True)
class _Content:
    """A patch that was read."""

    layer: Sdf.Layer  # has the parts in ``regions``, or everything
    regions: _Regions | None  # None for a whole copy
    places: Mapping[Sdf.Path, int | None]


class Version:
    """One content of a layer. It can be restored for as long as somebody holds it."""

    __slots__ = ("__weakref__", "digest", "next", "number", "patch")

    def __init__(self, number: int) -> None:
        self.number = number
        self.digest: str | None = None  # of its text, once somebody asked for it
        # What to put into ``next`` to get this one. The current version has none.
        self.patch: _Patch | None = None
        self.next: Version | None = None  # None too when the patch is a whole copy

    @property
    def size(self) -> int:
        """The bytes that this version holds by itself."""
        return self.patch.size if self.patch else 0


class UnreadableVersionError(SceneError):
    """USD wrote a version as text that it cannot read back (see ``usd_file``)."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"could not restore the stage: USD cannot read what a layer held: {reason}")
        self.reason = reason


@dataclass(frozen=True, slots=True)
class WayBack:
    """All that ``LayerHistory.restore`` puts back to get from ``start`` to ``version``, already read."""

    version: Version
    start: Version
    steps: tuple[tuple[Version, _Content], ...]


class _Counter:
    """Counts the notices of one layer. It refers to nothing, so the listener makes no cycle."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, _notice: object, _sender: object) -> None:
        self.count += 1


class LayerHistory:
    """The versions of ``layer``. The caller keeps the layer alive."""

    def __init__(self, layer: Sdf.Layer) -> None:
        self._layer = layer
        self._changes = _Counter()
        self._listener = Tf.Notice.Register(Sdf.Notice.LayersDidChangeSentPerLayer, self._changes, layer)
        self._copy: Sdf.Layer | None = None  # made when first needed: a host that only reads has none
        self._seen = 0  # the count of changes when the copy had the content of the layer
        self._doubts = 0  # how often ``distrust`` was called
        self._code_ran = False  # other code had the stage, and may have left something behind
        self._text: str | None = None  # of the copy, from before that code ran
        self._digest: tuple[tuple[int, int], str] | None = None  # when the text was read, and its digest
        self._numbers = itertools.count(1)
        self._number = next(self._numbers)
        self._current: weakref.ref[Version] | None = None  # weak: nobody may need the current version
        self._versions: weakref.WeakSet[Version] = weakref.WeakSet()

    # ------------------------------------------------------------------ versions

    def version(self) -> Version:
        """The version that the layer has now."""
        self._look()
        version = self._current() if self._current else None
        if version is None:
            version = self._add_version()
        return version

    def find(self, number: object) -> Version | None:
        """The version with ``number``, if somebody still holds it."""
        return next((version for version in self._versions if version.number == number), None)

    @property
    def size(self) -> int:
        """The bytes that the versions hold. The copy of the layer is not counted."""
        return sum(version.size for version in self._versions)

    def digest(self, *, read_again: bool = False) -> str:
        """Tells the text that the layer has now from any other.

        ``read_again`` is for a layer that was just saved: a save makes it clean, and in an open
        ``Sdf.ChangeBlock`` nothing else tells that it changed before.
        """
        # An edit makes the layer dirty at once, also when its notice comes later.
        now = (self._changes.count, self._doubts if self._layer.dirty else 0)
        if read_again or self._digest is None or self._digest[0] != now:
            self._digest = (now, _digest(self._layer.ExportToString()))
        return self._digest[1]

    def same(self, first: Version, second: Version) -> bool:
        """Whether two versions have the same text, also when changes lie between them.

        Raises:
            SceneError: one of them can no longer be read.
        """
        return first is second or self._digest_of(first) == self._digest_of(second)

    def _digest_of(self, version: Version) -> str:
        current = self.version()
        if version is current:
            version.digest = self.digest()
        elif version.digest is None:
            version.digest = _digest(self._text_of(version))
        return version.digest

    def _text_of(self, version: Version) -> str:
        """The text of an older version. The history stays as it is, also when this fails."""
        contents = [_read(node.patch) for node in reversed(self._path_to(version)) if node.patch]
        layer = contents.pop(0).layer if contents[0].regions is None else self._the_copy()
        if contents:
            scratch = Sdf.Layer.CreateAnonymous(_COPY_NAME)
            scratch.TransferContent(layer)
            for content in contents:  # only the first one can be a whole copy
                _put(content.layer, scratch, content.regions.own if content.regions else (), content.places)
            layer = scratch
        return str(layer.ExportToString())

    def way_back(self, version: Version) -> WayBack:
        """Read what ``restore`` needs to go to ``version``. The layer stays as it is.

        A host with several layers does this for all of them first, so that one version that USD
        cannot read leaves every layer unchanged.

        Raises:
            UnreadableVersionError: USD cannot read it.
            SceneError: the version is no longer kept.
        """
        return self._way(self.version(), version)  # ``version`` finds the changes that nobody told

    def restore(self, version: Version, way: WayBack | None = None) -> None:
        """Give the layer the content of ``version``. ``way`` is what ``way_back`` returned for it.

        Raises:
            SceneError: the version can no longer be read, or the layer did not take it.
        """
        current = self.version()
        if version is current:
            return
        if way is None or way.version is not version or way.start is not current:
            way = self._way(current, version)  # the layer changed since it was read
        self._go(way)
        self._seen = -1  # until the layer has it too: if that fails, the next look finds the difference
        try:
            self._fill_layer()
        except Exception:
            with contextlib.suppress(SceneError):  # without it, the next look finds the difference
                self._go(self._way(version, current))
            raise

    def distrust(self) -> None:
        """Compare the whole layer the next time: something may change it without a notice.

        From then on ``commit`` keeps whole copies. The code may have left a listener that edits
        the layer, or an open ``Sdf.ChangeBlock``, which holds back every notice. A call before the
        first version has no such effect: there is nothing yet to compare with.
        """
        self._doubts += 1
        if self._copy is not None:
            self._seen = -1
            self._code_ran = True
            if self._text is None:  # the code can edit the copy too: it is an open layer like any other
                self._text = self._copy.ExportToString()

    # ------------------------------------------------------------------ changes

    def begin(self) -> None:
        """Call it before a batch of operations, which ends with ``commit`` or ``roll_back``."""
        self._look()

    def commit(self, edits: Edits, report: StageReport) -> None:
        """Record the changes since ``begin``.

        Args:
            edits: where the operations may have changed the layer.
            report: what USD says that changed since ``begin``. When it shows a change that is not
                in ``edits``, the changes are left for the next look, which keeps a whole copy.
        """
        if self._code_ran:
            self.distrust()
            return
        if self._changes.count == self._seen:
            return
        copy = self._the_copy()
        regions = _regions(edits, (copy, self._layer))
        if len(regions.own) + len(regions.subtrees) > _MAX_PLACES or self._misses(regions, report):
            return
        old, new = _capture(copy, regions), _capture(self._layer, regions)
        if old == new:
            self._seen = self._changes.count
            return
        before = self._current() if self._current else None
        self._number = next(self._numbers)
        self._current = None
        if before is not None:
            before.patch, before.next = old, self._add_version()
        # Without a copy while it changes: if that is interrupted, the next look makes a new one.
        self._copy = None
        try:
            with _editable(copy):
                _put(self._layer, copy, regions.own, _places(self._layer, regions.subtrees))
        except Exception:
            _LOGGER.exception("could not follow a change of the scene: copying the whole layer")
            self._look()
        else:
            self._copy, self._seen = copy, self._changes.count

    def roll_back(self) -> bool:
        """Undo the changes since ``begin``. False when the layer did not take it."""
        if self._changes.count == self._seen and not self._code_ran:
            return True
        try:
            self._fill_layer()
        except Exception:  # the comparison below says whether it did
            _LOGGER.exception("could not restore the root layer after a failed batch")
        if self._layer.ExportToString() != self._the_copy().ExportToString():
            self.distrust()
            return False
        return True

    def _misses(self, regions: _Regions, report: StageReport) -> bool:
        """Whether the layer changed in a place that is not in ``regions``.

        No operation does that. Code that listens to the stage can, when it answers with an edit.
        """
        own, subtrees = set(regions.own), set(regions.subtrees)
        copy = self._the_copy()
        # Most often a prim that takes the change through a reference: it has no spec there, or the same.
        others = [
            path
            for path in report.paths
            if path not in own
            and not any(prefix in subtrees for prefix in path.GetPrefixes())
            and (copy.GetObjectAtPath(path) or self._layer.GetObjectAtPath(path))
        ]
        missed = (
            # A change that the stage does not show, such as one in a variant that is not selected.
            self._changes.count - self._seen > report.notices
            or len(others) > _MAX_PLACES
            or any(_spec_text(copy, path) != _spec_text(self._layer, path) for path in others)
        )
        if missed:
            _LOGGER.info("a scene operation changed more than it says: keeping a whole copy for undo")
        return missed

    # ------------------------------------------------------------------ the copy

    def _the_copy(self) -> Sdf.Layer:
        if self._copy is None:
            raise SceneError("the layer has no history yet")
        return self._copy

    def _add_version(self) -> Version:
        version = Version(self._number)
        self._current = weakref.ref(version)
        self._versions.add(version)
        return version

    def _look(self) -> None:
        """Make the copy, or find the changes that ``commit`` did not record.

        Without a copy, the layer has the content of the current version.
        """
        if self._copy is None:
            copy = Sdf.Layer.CreateAnonymous(_COPY_NAME)
            copy.TransferContent(self._layer)
            copy.SetPermissionToEdit(False)
            self._copy = copy
        elif self._seen != self._changes.count:
            text = self._copy.ExportToString() if self._text is None else self._text
            changed = text != self._layer.ExportToString()
            if changed:
                version = self._current() if self._current else None
                if version is not None:
                    version.patch = _Patch(_compress(text), whole=True)
                self._number = next(self._numbers)
                self._current = None
            if changed or self._text is not None:
                with _editable(self._copy):
                    self._copy.TransferContent(self._layer)
        self._text = None
        self._seen = self._changes.count

    def _fill_layer(self) -> None:
        """Give the layer the content of the copy. That also makes it dirty, whatever its format.

        Code can leave a layer that refuses edits. That must not stop an undo.
        """
        copy, layer = self._the_copy(), self._layer
        if layer.IsMuted():  # then USD keeps its content aside, and would bring it back later
            layer.SetMuted(False)
        locked = not layer.permissionToEdit
        if locked:
            layer.SetPermissionToEdit(True)
        start = self._changes.count
        try:
            layer.TransferContent(copy)
        finally:
            if locked:
                layer.SetPermissionToEdit(False)
        # One notice is ours. With more, other code has answered it with a change of its own.
        if self._changes.count > start + 1 and self._layer.ExportToString() != copy.ExportToString():
            raise SceneError("could not restore the stage: other code changes it at the same time")
        self._seen = self._changes.count

    def _path_to(self, version: Version) -> list[Version]:
        """The versions from ``version`` to the one next to the current one, or to a whole copy."""
        current = self._current() if self._current else None
        path: list[Version] = []
        node: Version | None = version
        while node is not None and node is not current:
            if node.patch is None:
                raise SceneError("could not restore the stage: that point is no longer kept")
            path.append(node)
            node = node.next
        return path

    def _way(self, start: Version, version: Version) -> WayBack:
        """From the current version, which is ``start``, to ``version``.

        Every patch is read before the copy changes, so that one that USD cannot read loses nothing.
        """
        steps = tuple((node, _read(node.patch)) for node in reversed(self._path_to(version)) if node.patch)
        return WayBack(version, start, steps)

    def _go(self, way: WayBack) -> None:
        """Give the copy the content of ``way.version``, which becomes the current one."""
        if not way.steps:
            return
        current, copy = way.start, self._the_copy()
        # If this fails half way, the older versions are lost, and the layer stays as it is.
        self._copy, self._current, self._number = None, None, next(self._numbers)
        try:
            for node, content in way.steps:
                copy = _step(copy, current, node, content)
                current = node
        except Exception as error:
            _LOGGER.exception("could not go back to an earlier version of a layer")
            raise SceneError("could not restore the stage: its earlier versions are lost") from error
        self._copy, self._current, self._number = copy, weakref.ref(way.version), way.version.number


def _step(copy: Sdf.Layer, current: Version | None, target: Version, content: _Content) -> Sdf.Layer:
    """Give ``copy`` the content of ``target``, and ``current`` the patch that goes back.

    Returns the copy to use from now on.
    """
    regions = content.regions
    if regions is None:
        back = _Patch(_compress(copy.ExportToString()), whole=True)
        copy = content.layer
        copy.SetPermissionToEdit(False)
    else:
        back = _capture(copy, regions)
        with _editable(copy):
            _put(content.layer, copy, regions.own, content.places)
        if _capture(copy, regions) != target.patch:
            raise SceneError("the content is not the same as before")
    if current is not None:
        current.patch, current.next = back, None if regions is None else target
    target.patch = target.next = None
    return copy


@contextlib.contextmanager
def _editable(copy: Sdf.Layer) -> Generator[None]:
    """Code that edits every open layer (``Sdf.Layer.GetLoadedLayers``) must not edit the copy."""
    copy.SetPermissionToEdit(True)
    try:
        yield
    finally:
        copy.SetPermissionToEdit(False)


class Parts:
    """What a layer has in the places of ``edits`` now, to put it back after a change there.

    For the undo of Kit, which has its own list of steps and needs no versions. ``metadata``: the fields of
    the layer itself too, such as the last time code of the stage. Without it they are left alone, and so are
    those of the parents of each place, because another change that Kit cannot undo may have set them since.
    """

    def __init__(self, layer: Sdf.Layer, edits: Edits, *, metadata: bool = False) -> None:
        self._layer = layer
        self._edits = edits
        self._metadata = metadata
        self._before = _capture(layer, _regions(edits, (layer,)))

    def put_back(self) -> None:
        """Give the layer what it had there.

        Raises:
            UnreadableVersionError: USD wrote it as text that it cannot read back; nothing was changed.
        """
        before = _read(self._before)
        now = _regions(self._edits, (before.layer, self._layer))
        # What is there now and was not before has no place, so it goes away.
        places = {path: before.places.get(path) for path in now.subtrees}
        own = [path for path in now.own if path in self._edits.prims or (self._metadata and path == _ROOT)]
        _put(before.layer, self._layer, own, places)


# ----------------------------------------------------------------------------- parts of a layer


def _regions(edits: Edits, states: Sequence[Sdf.Layer]) -> _Regions:
    """What ``edits`` names, as parts that exist in both ``states`` and subtrees that may not."""
    own, subtrees = {_ROOT}, set(edits.subtrees)
    for path in (*edits.prims, *edits.subtrees):
        for prefix in path.GetPrefixes():
            if not all(layer.GetObjectAtPath(prefix) for layer in states):
                subtrees.add(prefix)
                break
            own.add(prefix)
    for path, starts in edits.prims.items():
        if starts and path in own:
            names = {spec.name for layer in states for spec in layer.GetPrimAtPath(path).properties}
            subtrees |= {path.AppendProperty(name) for name in names if name.startswith(tuple(starts))}
    tops = Sdf.Path.RemoveDescendentPaths(list(subtrees))
    inside = set(tops)
    return _Regions(
        tuple(sorted(path for path in own if not any(prefix in inside for prefix in path.GetPrefixes()))),
        tuple(sorted(tops)),
    )


def _capture(layer: Sdf.Layer, regions: _Regions) -> _Patch:
    """What ``layer`` has in ``regions``."""
    found = Sdf.Layer.CreateAnonymous(".usda")
    places = _places(layer, regions.subtrees)
    for path in regions.own:
        if path != _ROOT:
            Sdf.CreatePrimInLayer(found, path)
    for path in regions.own:  # after the loop above, which lists the variant sets it makes in their prims
        _copy_own(layer, found, path)
    for path, place in places.items():
        if place is not None:
            _copy_all(layer, found, path)
    state = {
        "own": [str(path) for path in regions.own],
        "places": {str(path): place for path, place in places.items()},
        "text": found.ExportToString(),
    }
    return _Patch(_compress(json.dumps(state)), whole=False)


def _read(patch: _Patch) -> _Content:
    """Raises UnreadableVersionError when USD does not read the text back as it was."""
    text = _expand(patch.data)
    if patch.whole:
        return _Content(_read_text(text), None, {})
    state = json.loads(text)
    own = tuple(Sdf.Path(key) for key in state["own"])
    places = {Sdf.Path(key): place for key, place in state["places"].items()}
    return _Content(_read_text(state["text"]), _Regions(own, tuple(places)), places)


def _read_text(text: str) -> Sdf.Layer:
    layer = Sdf.Layer.CreateAnonymous(_COPY_NAME)
    try:
        if not layer.ImportFromString(text):
            raise UnreadableVersionError("USD gives no reason")
        again = layer.ExportToString()
    except Tf.ErrorException as error:
        raise UnreadableVersionError(first_line(error)) from error
    if again != text:
        raise UnreadableVersionError("it would come back different")
    return layer


def _places(layer: Sdf.Layer, paths: Iterable[Sdf.Path]) -> dict[Sdf.Path, int | None]:
    """The position of each spec among its siblings; None for one that does not exist."""
    return {
        path: _siblings(layer, path).index(path.name) if layer.GetObjectAtPath(path) else None
        for path in paths
    }


def _put(
    source: Sdf.Layer,
    target: Sdf.Layer,
    own: Iterable[Sdf.Path],
    places: Mapping[Sdf.Path, int | None],
) -> None:
    """Make ``target`` as ``source`` is in some parts, with the siblings in the same order."""
    counts: dict[tuple[Sdf.Path, bool], int] = {}
    for path in places:
        if target.GetObjectAtPath(path):
            _edit(target, Sdf.NamespaceEdit.Remove(path))
    present = [(place, path) for path, place in places.items() if place is not None]
    # From the first place to the last: then each one is right when it is taken.
    for place, path in sorted(present):
        _copy_all(source, target, path)  # as the last one of its siblings
        family = path.GetParentPath(), path.IsPropertyPath()
        if family not in counts:
            counts[family] = len(_siblings(target, path)) - 1
        if place < counts[family]:
            _reorder(target, path, place)
        counts[family] += 1
    for path in own:
        _copy_own(source, target, path)


def _copy_all(source: Sdf.Layer, target: Sdf.Layer, path: Sdf.Path) -> None:
    if not Sdf.CopySpec(source, path, target, path):
        raise SceneError(f"could not copy {path}")


def _copy_own(source: Sdf.Layer, target: Sdf.Layer, path: Sdf.Path) -> None:
    """Copy the fields of the spec at ``path`` and leave its children as they are."""

    def copy_field(*_: Any) -> bool:  # noqa: ANN401 - eight arguments that say which field it is
        return True

    def keep_children(*_: Any) -> bool:  # noqa: ANN401
        return False

    if not Sdf.CopySpec(source, path, target, path, copy_field, keep_children):
        raise SceneError(f"could not copy {path}")


def _reorder(layer: Sdf.Layer, path: Sdf.Path, place: int) -> None:
    """Move the spec at ``path`` to ``place`` among its siblings. USD cannot do it in one step."""
    holder = Sdf.Path("/lmchat_aside")
    while layer.GetObjectAtPath(holder):
        holder = Sdf.Path(f"{holder}_")
    is_property = path.IsPropertyPath()
    if is_property:
        Sdf.CreatePrimInLayer(layer, holder)
    aside = holder.AppendProperty("aside") if is_property else holder
    at_end = Sdf.NamespaceEdit.atEnd
    _edit(layer, Sdf.NamespaceEdit.ReparentAndRename(path, aside.GetParentPath(), aside.name, at_end))
    _edit(layer, Sdf.NamespaceEdit.ReparentAndRename(aside, path.GetParentPath(), path.name, place))
    if is_property:
        _edit(layer, Sdf.NamespaceEdit.Remove(holder))


def _edit(layer: Sdf.Layer, edit: Sdf.NamespaceEdit) -> None:
    batch = Sdf.BatchNamespaceEdit()
    batch.Add(edit)
    if not layer.Apply(batch):
        raise SceneError(f"could not edit {edit.currentPath}")


def _siblings(layer: Sdf.Layer, path: Sdf.Path) -> Any:  # noqa: ANN401 - a view that pxr has no name for
    """The specs next to the one at ``path``, in order: properties of one prim, or prims of one parent."""
    parent = layer.GetPrimAtPath(path.GetParentPath())  # the layer itself for a root prim
    return parent.properties if path.IsPropertyPath() else parent.nameChildren


def _spec_text(layer: Sdf.Layer, path: Sdf.Path) -> str:
    spec = layer.GetObjectAtPath(path)
    return str(spec.GetAsText()) if spec else ""


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _compress(text: str) -> bytes:
    return zlib.compress(text.encode("utf-8", "surrogatepass"), 1)


def _expand(data: bytes) -> str:
    return zlib.decompress(data).decode("utf-8", "surrogatepass")
