# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The saved chats of one window, over a ``HistoryStore``. Kit-free.

``SessionManager`` holds the current session and an index of the saved ones, so a host
(the Kit window, a future CLI) can list past chats, open one, start a new one, delete
one, and save the current chat after every turn.

Rules:
    - The host calls everything from one thread. ``record`` adds what is new to one file
      after a turn; ``refresh`` and ``restore_latest`` read the session files that changed since
      the last time, at startup or when the user asks; ``summaries`` reads nothing.
    - Only ``record_after_turn_async`` and ``read_rest_async`` use another thread (AGENTS.md 2.2). What to
      save is decided at once, on the thread of the host: a ``ChatSession``, which nobody changes. A
      thread only writes it (``_Save``). Saves are done one at a time and in order, and every
      method that reads or writes files first waits for the one that is under way
      (``finish_save``), so it never goes on from an old state.
    - A crash leaves the chat as it was before the save, or as it is after it (``HistoryStore.save``).
    - A new session gets its file with its first ``record``, so an empty chat leaves no
      file.
    - A bad file never stops the host. A corrupt file is moved to the quarantine folder
      (``HistoryStore.quarantine``) and reported in a notice; a file that cannot be read
      for another reason is skipped and reported, and left where it is. So is a corrupt one whose name
      LM Chat did not give. A file of another program is left alone, and nothing is said.
    - The start does not wait for a long list: ``restore_latest`` reads for ``START_SCAN_S`` seconds at
      most, the newest chats first. If some are left (``incomplete``), the host shows what there is and
      calls ``read_rest_async``, which reads them in a thread, and then ``refresh``.
    - A v1 file is never written: continuing its chat saves a copy (``record``).
    - One host per history folder at a time. A second one restores the same newest chat. No save
      replaces what another host wrote: who saves second goes on in a file of its own, and
      both chats are listed. ``take_split_notice`` and ``record_before_leaving`` have the words for
      the user. ``record`` writes a chat again that another host deleted;
      ``record_before_leaving`` and ``record_at_exit``, which the user did not ask for, do not
      restore its file.
    - An operation the user asked for that fails (a save, opening or deleting a chat)
      raises ``ConfigError`` with a message the host shows as is. The current session
      is unchanged then.
    - The save after a turn never raises (``record_after_turn``): the turn ended well, whatever
      becomes of its file.
    - With no home folder and no ``LM_CHAT_STORAGE_PATH`` there is no place for the files, and the
      host keeps its chats in memory only (``open_saved_chats``). So it does if the user does not
      want them saved: then the files that are there stay, and are not read.
    - Only messages are saved. Provider settings, and with them API keys and request
      headers, are never part of a session.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

from ..domain.errors import ConfigError
from ..domain.messages import Message, Role
from .chat_files import export_to_folder, import_chat, typed_path
from .history import (
    DEFAULT_TITLE,
    ChatSession,
    CorruptFileError,
    HistoryStore,
    NotReplaced,
    SessionScan,
    SessionSummary,
    generate_title,
    goes_on_in,
    is_own_file,
    new_session_id,
)
from .settings import SettingsStore

__all__ = [
    "START_SCAN_S",
    "Clock",
    "SessionManager",
    "describe_session",
    "filter_sessions",
    "open_saved_chats",
]

_LOG = logging.getLogger(__name__)

Clock = Callable[[], float]

START_SCAN_S = 0.1
"""How long a start reads chats that the index of the list does not know. After an update from 2.0 that is all
of them, and hundreds of long chats can take seconds."""


def filter_sessions(summaries: Iterable[SessionSummary], query: str) -> tuple[SessionSummary, ...]:
    """The summaries whose title contains ``query``, ignoring case; all of them for a blank query."""
    needle = query.strip().casefold()
    return tuple(s for s in summaries if needle in s.title.casefold())


def describe_session(summary: SessionSummary) -> str:
    """One list line: title, local time of the last change, number of messages."""
    try:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(summary.updated_at))
    except (OverflowError, OSError, ValueError):  # a time the platform cannot convert
        when = "unknown date"
    count = summary.message_count
    return f"{summary.title} ({when}, {count} message{'' if count == 1 else 's'})"


def _unreadable(count: int) -> str:
    """'1 chat history file could not be read and was' (plural for more than one)."""
    if count == 1:
        return "1 chat history file could not be read and was"
    return f"{count} chat history files could not be read and were"


def _summary(session: ChatSession) -> SessionSummary:
    return SessionSummary(session.id, session.title, session.updated_at, len(session.messages))


def _title(messages: Sequence[Message]) -> str:
    for message in messages:
        if message.role == Role.USER and message.content.strip():
            return generate_title(message.content)
    return DEFAULT_TITLE


def _why_not_saved(exc: Exception) -> str:
    """The reason of a failed save after a turn, for a notice."""
    if isinstance(exc, ConfigError):
        _LOG.warning("history: the chat was not saved: %s", exc)
        return str(exc)
    _LOG.error("history: the chat was not saved", exc_info=exc)
    return "unexpected error. See the log for details."


class _Save:
    """One save, which any thread can write. ``before`` is the save that has to come first, if any.

    ``write`` does it once. A second thread that calls it waits for the first one. So the host never
    depends on a thread that has not started: it can do the save itself. Afterwards ``session`` says
    what is in the file, and ``error`` why the save failed. After a failure the next save writes
    everything that is missing, because its session has all the messages.
    """

    def __init__(self, store: HistoryStore, session: ChatSession, before: _Save | None) -> None:
        self.session = session
        self.error: Exception | None = None
        self._store = store
        self._before = before
        self._done = False
        self._lock = threading.Lock()

    def write(self, limit_s: float | None = None) -> None:
        """Do the save, or wait until it is done. A save that fails does not raise.

        Raises:
            TimeoutError: another thread is doing it, and did not end in ``limit_s`` seconds.
        """
        if not self._lock.acquire(timeout=-1 if limit_s is None else limit_s):
            raise TimeoutError
        try:
            if self._done:
                return
            if self._before is not None:
                self._before.write(limit_s)
                left = self._before.session  # its file can have another name now
                self.session = replace(self.session, id=left.id, stored=left.stored)
                self._before = None
            try:
                self.session = self._store.save(self.session)
            except Exception as exc:
                self.error = exc
            self._done = True
        finally:
            self._lock.release()


class SessionManager:
    """The current session and the index of saved sessions (see the module docstring)."""

    def __init__(self, store: HistoryStore, *, clock: Clock = time.time) -> None:
        self._store = store
        self._clock = clock
        self._index: dict[str, SessionSummary] = {}
        self._current = self._fresh()
        self._save: _Save | None = None  # the last one that a thread does, until its result is taken
        self._split: str | None = None  # what ``take_split_notice`` returns
        self._incomplete = False

    @property
    def store(self) -> HistoryStore:
        """Where sessions are saved."""
        return self._store

    @property
    def current(self) -> ChatSession:
        """The session the host shows, as last recorded or opened."""
        return self._current

    @property
    def saved_count(self) -> int:
        """How many messages of the current session are in its file, the first ones.

        A save that a thread is doing does not count before ``finish_save``.
        """
        stored = self._current.stored
        return 0 if stored is None else len(stored.messages)

    @property
    def incomplete(self) -> bool:
        """Whether the list lacks chats that there was no time to read at the start (``read_rest_async``)."""
        return self._incomplete

    def summaries(self, query: str = "") -> tuple[SessionSummary, ...]:
        """Saved sessions, newest first, from the index (no disk access); see ``filter_sessions``."""
        ordered = sorted(self._index.values(), key=lambda s: (s.updated_at, s.id), reverse=True)
        return filter_sessions(ordered, query)

    def finish_save(self, limit_s: float | None = None) -> str | None:
        """Wait for the save that a thread is doing, if any. Returns why the chat was not saved, or None.

        A host that closes calls it first, with the seconds that it can wait.

        Raises:
            TimeoutError: the save did not end in ``limit_s`` seconds. It goes on.
        """
        save = self._save
        if save is None:
            return None
        save.write(limit_s)
        self._save = None
        self._note_split(save.session)
        if save.error is not None:
            old_id, self._current = self._current.id, save.session
            if old_id != self._current.id and (listed := self._index.get(old_id)) is not None:
                self._index[self._current.id] = replace(listed, id=self._current.id)  # an earlier save did it
                if goes_on_in(old_id, self._current.id):
                    del self._index[old_id]
            return _why_not_saved(save.error)
        self._set_saved(save.session)
        return None

    def take_split_notice(self) -> str | None:
        """What to tell the user when a save after a turn left the current session in a file of its own.

        That is so when another host had changed its file. Each time, it is returned once.
        """
        notice, self._split = self._split, None
        return notice

    def _note_split(self, saved: ChatSession) -> None:
        """Keep the notice, if ``saved``, the current session as a save left it, is another chat now."""
        old_id = self._current.id
        if saved.id != old_id and not goes_on_in(old_id, saved.id):
            self._split = (
                f'"{saved.title}" had changed in another window, so yours goes on as a separate chat.'
            )

    def _finish_save_to_leave(self) -> None:
        """``finish_save`` before another session takes the place of the current one.

        Raises:
            ConfigError: that save failed, and the current session has the only copy of the turn.
        """
        if (reason := self.finish_save()) is not None:
            raise ConfigError(reason)

    def refresh(self) -> str | None:
        """Read the list of the saved sessions again. Returns a notice for the user, or None.

        Corrupt files are moved to the quarantine folder; other unreadable files are
        skipped. Both are named in the notice.

        Raises:
            ConfigError: the history directory exists but cannot be listed; the index
                is unchanged.
        """
        return self._list(self._store.scan)

    async def read_rest_async(self) -> None:
        """Read, in a thread, the chats that ``restore_latest`` left. Then ``refresh`` does not wait for them.

        The thread changes nothing here: it only notes them in the index of the folder.
        """
        try:
            await asyncio.to_thread(self._store.scan)
        except (ConfigError, RuntimeError) as exc:  # the folder is gone, or the event loop is closing
            _LOG.warning("history: the older chats were not read: %s", exc)

    def _list(self, look: Callable[[], SessionScan]) -> str | None:
        """``refresh`` with what ``look`` finds."""
        self.finish_save()
        scan = look()
        self._incomplete = scan.unread > 0
        moved: list[Path] = []
        skipped = list(scan.unreadable)
        for name in scan.corrupt:
            try:
                moved.append(self._store.quarantine(name))
            except KeyError:
                continue  # deleted since the scan
            except ConfigError as exc:
                _LOG.warning("history: %s could not be quarantined: %s", name, exc)
                skipped.append(name)
        self._index = {s.id: s for s in scan.sessions}
        notes: list[str] = []
        if moved:
            where = self._store.quarantine_directory
            names = ", ".join(sorted(path.name for path in moved))
            notes.append(f"{_unreadable(len(moved))} moved to {where}: {names}.")
        if skipped:
            notes.append(f"{_unreadable(len(skipped))} skipped: {', '.join(sorted(skipped))}.")
        return " ".join(notes) or None

    def restore_latest(self) -> str | None:
        """At startup: refresh, then make the newest saved session current (none: a new one).

        Temporary files that interrupted writes left behind are deleted first. Returns a
        notice for the user, or None. Never raises for a bad file or directory. The list can lack
        older chats (``incomplete``).
        """
        if removed := self._store.remove_stale_temp_files():
            _LOG.info("history: %d abandoned temporary file(s) deleted", removed)
        try:
            notice = self._list(partial(self._store.scan, START_SCAN_S))
        except ConfigError as exc:
            _LOG.warning("history: cannot read the saved chats: %s", exc)
            self._current = self._fresh()
            return f"Chat history could not be read ({exc}). Starting a new chat."
        notes = [notice] if notice else []
        for summary in self.summaries():
            try:
                self.open(summary.id)
            except ConfigError as exc:  # changed or removed since the scan
                notes.append(str(exc))
                continue
            break
        else:
            self._current = self._fresh()
        return " ".join(notes) or None

    def open(self, session_id: str) -> ChatSession:
        """Make the saved session ``session_id`` current and return it.

        Raises:
            ConfigError: it cannot be opened; the message says why. A corrupt file is
                moved to the quarantine folder first. Or the save that a thread was doing failed.
        """
        self._finish_save_to_leave()
        if session_id == self._current.id:
            return self._current
        try:
            session = self._store.load(session_id)
        except KeyError:
            self._index.pop(session_id, None)
            raise ConfigError("That chat no longer exists.") from None
        except CorruptFileError as exc:
            if not is_own_file(exc.file_name):  # it may be of anybody, and stays where it is
                raise ConfigError(f"That chat could not be opened: {exc}") from None
            self._index.pop(Path(exc.file_name).stem, None)
            _LOG.warning("history: %s is not a valid session: %s", session_id, exc)
            raise ConfigError(self._quarantine_note(exc.file_name)) from None
        except ConfigError as exc:
            raise ConfigError(f"That chat could not be opened: {exc}") from None
        self._index.pop(session_id, None)  # the list was old, and the chat has another id now
        self._current = session
        self._index[session.id] = _summary(session)
        return session

    def start_new(self) -> ChatSession:
        """Make a new, empty session current. Nothing is written until it is recorded.

        Raises:
            ConfigError: the save that a thread was doing failed, so the current session stays.
        """
        self._finish_save_to_leave()
        self._current = self._fresh()
        return self._current

    def delete(self, session_id: str) -> bool:
        """Delete the saved session ``session_id``. True when it was the current one.

        Deleting the current session makes a new, empty one current.

        Raises:
            ConfigError: the file could not be deleted.
        """
        is_current = session_id == self._current.id
        self.finish_save()
        if is_current:  # that save can have given it another id
            session_id = self._current.id
        self._store.delete(session_id)
        self._index.pop(session_id, None)
        if session_id != self._current.id:
            return False
        self._current = self._fresh()
        self._split = None
        return True

    def export_current(self, messages: Sequence[Message]) -> Path:
        """Write the current session, with ``messages``, to a new file for the user. Returns its path.

        They can be more than what is saved: a turn that a provider error ended is on the screen too.

        Raises:
            ConfigError: there are no messages, or the file could not be written.
        """
        self.finish_save()
        session = self._current
        if tuple(messages) != session.messages:
            session = self._with(messages)
        return export_to_folder(session, self._store.exports_directory)

    def import_file(self, typed: str) -> ChatSession:
        """Save the chat of an exported file as a new one, which is then in the list. The current one stays.

        ``typed``: what the user wrote as its path (``app.chat_files.typed_path``).

        Raises:
            ConfigError: nothing was imported; the message says why.
        """
        self.finish_save()
        session = import_chat(self._store, typed_path(typed, self._store.exports_directory))
        self._index[session.id] = _summary(session)
        return session

    def record(self, messages: Sequence[Message]) -> None:
        """Set the messages of the current session and save it.

        A new session is titled after its first user message. A session read from a file of an older
        version gets a new id and goes on in a new file (``app.history``). So does a session whose
        file another host changed (``take_split_notice``).

        Raises:
            ConfigError: the file could not be written. The current session keeps the
                messages, so the next ``record`` writes them all.
        """
        self.finish_save()
        self._current = self._with(messages)
        saved = self._store.save(self._current)
        self._note_split(saved)
        self._set_saved(saved)

    def record_after_turn(self, messages: Sequence[Message]) -> str | None:
        """``record`` once a turn has ended. Returns why the chat was not saved, or None.

        It never raises: the answer is there and the changes are made, so the host reports the
        turn as it ended and shows the reason in a notice.
        """
        try:
            self.record(messages)
        except Exception as exc:
            return _why_not_saved(exc)
        return None

    async def record_after_turn_async(self, messages: Sequence[Message]) -> str | None:
        """``record_after_turn`` that leaves the disk to a thread, so the host does not wait for it.

        The messages are in ``current`` at once. If the task is cancelled, the save goes on, or
        the next method that is called does it.
        """
        try:
            self._current = self._with(messages)
            save = self._save = _Save(self._store, self._current, self._save)
            try:
                await asyncio.to_thread(save.write)
            except RuntimeError:  # the event loop is closing and has no more threads
                save.write()
            if self._save is save:
                return self.finish_save()
        except Exception as exc:
            return _why_not_saved(exc)
        return None if save.error is None else _why_not_saved(save.error)

    def record_at_exit(self, messages: Sequence[Message]) -> None:
        """``record`` for a host that closes: the user did not ask for this save.

        So it never overwrites or restores what another host did to the file since this
        one last read or wrote it:

        - unchanged: saved in the same file, like ``record``;
        - changed, or it cannot be checked: saved as another chat, under a new id;
        - gone, but a damaged version of it is in quarantine: also saved under a new id,
          because that version may be the only other one;
        - gone otherwise: not saved, so a deleted chat stays deleted.

        Raises:
            ConfigError: nothing could be written; every existing file is unchanged.
        """
        self.finish_save()
        session = self._with(messages)
        old_id = self._current.id
        result = self._save_if_unchanged(session)
        if result is NotReplaced.MISSING and not self._store.in_quarantine(old_id):
            _LOG.warning("history: chat %s is no longer in the history folder; it is not saved", old_id)
        elif isinstance(result, NotReplaced):
            self._save_copy(session, result)

    def record_before_leaving(self, messages: Sequence[Message]) -> str | None:
        """``record`` before the host shows another chat: the user asked only to leave.

        Like ``record_at_exit``, it never overwrites or restores what another host did.
        If the file was changed there, or is gone, the chat is saved under a new id. Returns
        a notice for the user then, else None.

        Raises:
            ConfigError: nothing was saved, also when the file cannot be checked or
                replaced now: the user can try again. Every existing file is unchanged.
        """
        self.finish_save()
        session = self._with(messages)
        old_id = self._current.id
        result = self._save_if_unchanged(session)
        if not isinstance(result, NotReplaced):
            return None
        if result is NotReplaced.UNAVAILABLE:
            raise ConfigError("its file could not be read or replaced; another program may be using it")
        self._save_copy(session, result)
        if result is NotReplaced.CHANGED:
            return f'"{session.title}" had changed in another window, so a separate copy was saved.'
        self._index.pop(old_id, None)
        return f'"{session.title}" is no longer in the history folder, so it was saved as a new chat.'

    def _save_if_unchanged(self, session: ChatSession) -> ChatSession | NotReplaced:
        """Save ``session``, the current one with new messages, unless another host touched its file."""
        if self._current.legacy and self._store.is_missing(self._current):
            return NotReplaced.MISSING
        result = self._store.save_if_unchanged(session)
        if not isinstance(result, NotReplaced):
            self._set_saved(result)
        return result

    def _save_copy(self, session: ChatSession, reason: NotReplaced) -> None:
        copy = self._store.save(replace(session, id=new_session_id()))
        _LOG.warning(
            "history: the file of chat %s is %s; this window's chat was saved as %s",
            session.id,
            reason.value,
            copy.id,
        )
        self._set_saved(copy)

    def _set_saved(self, session: ChatSession) -> None:
        old_id, self._current = self._current.id, session
        if goes_on_in(old_id, session.id):
            self._index.pop(old_id, None)  # its file is not listed any more
        self._index[session.id] = _summary(session)

    def _with(self, messages: Sequence[Message]) -> ChatSession:
        """The current session with ``messages``; under a new id if its file is a v1 file."""
        session = self._current
        if session.legacy:
            session = replace(session, id=new_session_id(), legacy=False)
        now = self._clock()
        title = session.title if session.title != DEFAULT_TITLE else _title(messages)
        created = session.created_at if session.messages else now
        return replace(session, title=title, created_at=created, updated_at=now, messages=tuple(messages))

    def _fresh(self) -> ChatSession:
        now = self._clock()
        return ChatSession(new_session_id(), DEFAULT_TITLE, now, now, ())

    def _quarantine_note(self, file_name: str) -> str:
        try:
            moved = self._store.quarantine(file_name)
        except KeyError:
            return "That chat no longer exists."
        except (ConfigError, ValueError) as exc:
            return f"That chat could not be read: {exc}"
        return f"That chat could not be read and was moved to {moved}."


def _settings_save_chats(path: Path | None) -> bool:
    """``save_history`` of the settings file. True, its default, if the file cannot be read.

    Then the connection says what is wrong with the file, and there is no agent to chat with.
    """
    try:
        return SettingsStore(path).save_history()
    except ConfigError:
        return True


def open_saved_chats(
    *, wanted: bool = True, settings_path: Path | None = None
) -> tuple[SessionManager | None, str | None]:
    """The saved chats of this user, for a host that starts.

    Two switches have to be on: ``wanted``, which is the host's own, and ``save_history`` of the settings
    file (``settings_path``: another file than the usual one). If one is off, None and nothing to say. The
    file is not read if the host's own is off.

    When there is no place to save them (see the module docstring), None and a notice for the user.
    """
    if not wanted or not _settings_save_chats(settings_path):
        return None, None
    try:
        return SessionManager(HistoryStore()), None
    except ConfigError as exc:
        _LOG.warning("history: chats are not saved: %s", exc)
        return None, f"Chats are not saved: {exc}."
