# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Chat window (omni.ui): it draws the chat and passes the clicks on to ``app.chat.ChatController``.

Owner: work piece (d), kit and UI.

What sending, Stop, saving and changing chats do is in ``app.chat``, and what is drawn of a chat in ``_plan``,
both without Kit, where pytest covers them. The colors are in ``_theme``. Here is only what omni.ui needs:
    - Everything runs on Kit's main thread, and nothing blocks: each event is rendered as it arrives.
    - The header has the model in use, "Chats", "New" and the gear. The gear, and the model at its own tab,
      turn the same window to the settings (``kit.settings``), and Back or the gear turn it to the chat. The
      chat is only hidden meanwhile: an answer goes on, and the prompt and the scroll stay as they are.
    - While other AIs can reach the open stage, a line below the header says so, and leads to that setting.
    - "Chats" shows and hides the past sessions, newest first, with a title filter, Refresh, Open and Delete
      (two clicks: Delete, then Confirm). "New" starts an empty session. None of them runs while a turn is
      running.
    - Below that list, "Export this chat" writes the open one to a file, and shows its path in a field from
      which it can be copied. "Import a chat" asks for the path of such a file. There is no file dialog:
      ``app.chat_files`` says why.
    - omni.ui cannot show some text: all of it goes through ``displayable``. Any other error is
      logged and reported in a notice by the controller (``ChatController._render``).
    - While stage changes are approved for the session or by the settings, a row says that they run without
      asking, and "Ask again" withdraws it.
    - The approval of a change is asked in a card at the end of the chat (``approval.ApprovalCard``). When it
      comes up, the window comes to the front and turns to the chat, and what was typed stays, also in the
      settings. While it waits, the saved chats give their room to it, the header and the status say so, a
      new line of the chat does not push it away, and "Show it" leads back to it. ``app.window_approval``
      decides all of it: here is only how it is drawn, and where it is now (``question_sight``).
    - What went wrong is told in a card at the end of the chat, above that question (``problems``). "Open
      settings" on it goes to the tab with what can help. It is not there in a window without settings.
    - An answer is drawn without its Markdown: paragraphs, headings, and code in a dark box (``_markdown``).
      While it comes, its labels stay and get the new text.
    - "Copy" next to what the user sent, and below each answer, puts that text into the clipboard as it came
      (``_clipboard``), and nothing else does. The last one that was copied is marked.
    - In a narrow window, a ``ui.Label`` wraps. A button and a folded line cannot, so their text is cut to the
      width of the window (``_display.fitted``), again each time it changes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any, cast

import omni.kit.app
from omni import ui

from ..agent.events import AgentEvent
from ..app.chat import DISCARD_LABEL, ChatController, ChatView
from ..app.history import SessionSummary
from ..app.panel_state import Tab
from ..app.problems import Problem
from ..app.sessions import describe_session, filter_sessions
from ..app.settings_panel import SettingsController
from ..app.window_approval import Question, QuestionView, Sight, WindowApproval, status_while_asking
from ..domain.messages import Message
from . import _clipboard
from ._display import CHARACTER_PX, displayable, fitted
from ._markdown import Look, Segment, kept
from ._plan import Canvas, Item, Shape, TranscriptPlan
from ._sight import Drawn, IntoSight, TooHigh
from ._theme import COPY_ICON, SETTINGS_ICON, STYLE, WINDOW_STYLE
from .approval import ApprovalCard
from .problems import ProblemCards
from .settings import WAITING_TITLE, SettingsPage

WINDOW_TITLE = "LM Chat"
PROMPT_HINT = "Ask about the stage"
NO_MODEL = "No model"
OTHER_AIS_ON = "Other AIs: on"
OTHER_AIS_FAILED = "Other AIs: not running"
_OTHER_AIS_TIPS = {
    OTHER_AIS_ON: "They can read the open stage, and ask you for changes",
    OTHER_AIS_FAILED: "Their server is on in the settings, and does not run. Click to see why",
}
IMPORT_HINT = (
    "Paste the path of the exported file. The model gets all that is in it, so import only the chats of "
    "people that you trust."
)
NOT_COPIED = "LM Chat could not copy this: the clipboard of this app does not work. The log says why."

_WIDTH = 480
_MARGIN = 10
_GAP = 4
_CARD_WIDTH = 85  # percent of the transcript, for what the user sent. In a window of 320 points, 40 are left
_COPY_SIZE = 24
_CHATS_WIDTH = 50
_NEW_WIDTH = 42
_GEAR_WIDTH = 34
_DELETE_WIDTH = 60
_CONFIRM_WIDTH = 66
_CANCEL_WIDTH = 60
_EXPORT_WIDTH = 128
_IMPORT_WIDTH = 106
_FOLDER_WIDTH = 92
_SHOW_WIDTH = 64
_OTHER_AIS_WIDTH, _OTHER_AIS_FAILED_WIDTH = 106, 158
_SCROLLBAR = 12
_BUTTON_PADDING = 14
# What is not text in a window, in each line whose text has to fit: the rest is for the text.
_AROUND_MODEL = _MARGIN + 58 + _CHATS_WIDTH + _NEW_WIDTH + _GEAR_WIDTH + 6 * _GAP + _BUTTON_PADDING
_AROUND_FOLD = 2 * _MARGIN + _SCROLLBAR + 28  # the arrow
_AROUND_CHAT = 2 * _MARGIN + _SCROLLBAR + _BUTTON_PADDING
_AROUND_CARD = 2 * _MARGIN + _SCROLLBAR
_EDGE = 16  # nearer than this to its end, the chat shows it


@contextmanager
def _margins() -> Generator[None]:
    """Some room at both sides of one widget."""
    with ui.HStack(height=0):
        ui.Spacer(width=_MARGIN)
        yield
        ui.Spacer(width=_MARGIN)


def _style_of(segment: Segment, text: str) -> str:
    """The name of the style of its label. ``text`` is that of a paragraph."""
    return text if segment.look is Look.TEXT else segment.look.value


class _Text:
    """A message or a notice of the transcript, created in the current omni.ui container.

    ``on_copy`` is called when the user presses "Copy", which a message has and a notice has not.
    """

    def __init__(self, item: Item, on_copy: Callable[[_Text], None]) -> None:
        self._item = item
        self._on_copy = on_copy
        self._copy: Any = None  # the button
        self._labels: list[Any] = []
        self._answer: Any = None  # the container of the labels of an answer
        self._shown: tuple[Segment, ...] = ()  # what they show, one each
        if item.shape is Shape.CARD:
            self._draw_card()
        elif item.message is not None:
            self._draw_answer()
        else:
            self._add_segments(item.segments, item.blocks[-1].style)

    def _draw_card(self) -> None:
        # No Direction.RIGHT_TO_LEFT: that is only the order, and what is left over stays at the right.
        with ui.HStack(height=0, spacing=_GAP):
            ui.Spacer()
            self._draw_copy()
            with ui.ZStack(width=ui.Percent(_CARD_WIDTH), height=0):
                ui.Rectangle(name="user")
                self._add_segments(self._item.segments, "user")

    def _draw_answer(self) -> None:
        with ui.VStack(height=0, spacing=2):
            self._answer = ui.VStack(height=0, spacing=8)
            self._draw_copy()  # below, where the user is after reading a long one
        self._show_answer()

    def _draw_copy(self) -> None:
        self._copy = ui.Button(
            "",
            name="copy",
            width=_COPY_SIZE,
            height=_COPY_SIZE,
            image_url=COPY_ICON,
            image_width=14,
            image_height=14,
            tooltip="Copy",
            identifier="lm_chat_copy",
            clicked_fn=partial(self._on_copy, self),
        )

    def _show_answer(self) -> None:
        """Show the segments of the answer as it is now, in the labels that are there if they can."""
        now = self._item.segments
        stay = kept(self._shown, now)
        if stay < len(self._labels):
            self._answer.clear()
            self._labels.clear()
        style = self._item.blocks[-1].style
        for label, old, new in zip(self._labels, self._shown, now, strict=False):
            if new.look is not old.look:
                label.name = _style_of(new, style)
            if new.text != old.text:
                label.text = displayable(new.text)
        if stay < len(now):
            with self._answer:
                self._add_segments(now[stay:], style)
        self._shown = now

    def _add_segments(self, segments: Sequence[Segment], name: str) -> None:
        """Draw ``segments`` in the current container. ``name`` is the style of their paragraphs."""
        for segment in segments:
            draw = self._draw_code if segment.look is Look.CODE else self._draw_label
            self._labels.append(draw(segment.text, _style_of(segment, name)))

    def _draw_code(self, text: str, name: str) -> Any:  # noqa: ANN401 - omni has no stubs
        with ui.ZStack(height=0):
            ui.Rectangle(name="code")
            return self._draw_label(text, name)

    def _draw_label(self, text: str, name: str) -> Any:  # noqa: ANN401 - omni has no stubs
        return ui.Label(displayable(text), name=name, word_wrap=True, hide_text_after_hash=False, height=0)

    @property
    def message(self) -> str:
        """What "Copy" copies: the text of the message, and not what the label shows of it."""
        return self._item.message or ""

    def mark_copied(self, copied: bool) -> None:
        """Say on the button that this is what was copied last, or stop saying it."""
        if self._copy is not None:
            self._copy.checked = copied
            self._copy.tooltip = "Copied" if copied else "Copy"

    def texts(self) -> list[str]:
        """The text of each block. The last one is what the labels show now."""
        shown = "\n\n".join(str(label.text) for label in self._labels)
        headings = [displayable(block.text) for block in self._item.blocks[:-1]]
        return [*headings, shown.removeprefix(self._item.lead)]

    def scroll_here(self) -> None:
        """Bring its end into view."""
        in_card = self._item.shape is Shape.CARD
        (self._labels[-1] if self._copy is None or in_card else self._copy).scroll_here_y(1.0)

    def set_width(self, width: float) -> None:
        """Nothing to do: the labels wrap."""

    def changed(self) -> None:
        """Show the text that the item has now. It is not the one that was copied any more."""
        self._show_answer()
        if self._copy is not None and self._copy.checked:
            self.mark_copied(False)

    def destroy(self) -> None:
        """Let go of the callback, which refers back to this object and would keep the widget alive."""
        button, self._copy = self._copy, None
        if button is not None:
            button.destroy()


class _Fold:
    """A folded line of the transcript, created in the current omni.ui container.

    Its content is built when the user unfolds it (``build_fn``), so a long result costs no label before.
    """

    def __init__(self, item: Item, width: float) -> None:
        self._item = item
        self._width = width
        self._label: ui.Label | None = None  # the text of reasoning, which grows
        self._frame = ui.CollapsableFrame(
            item.title(width), collapsed=True, height=0, identifier="lm_chat_fold"
        )
        self._frame.set_build_fn(self._build)
        self._frame.set_collapsed_changed_fn(self._on_collapsed_changed)

    def _build(self) -> None:
        self._label = None
        if self._frame.collapsed:
            return
        with ui.VStack(height=0, spacing=_GAP):
            for block in self._item.blocks:
                self._label = ui.Label(
                    displayable(block.text),
                    name=block.style,
                    word_wrap=True,
                    hide_text_after_hash=False,
                    height=0,
                )

    def _on_collapsed_changed(self, collapsed: bool) -> None:
        if not collapsed:
            self._frame.rebuild()

    def texts(self) -> list[str]:
        """The text of each block, folded or not."""
        return [displayable(block.text) for block in self._item.blocks]

    def scroll_here(self) -> None:
        """Bring its end into view."""
        self._frame.scroll_here_y(1.0)

    def set_width(self, width: float) -> None:
        """Fit the line in ``width``."""
        self._width = width
        title = self._item.title(width)
        if self._frame.title != title:
            self._frame.title = title

    def changed(self) -> None:
        """Show what the item has now. Of the content, only what is unfolded."""
        self.set_width(self._width)
        if self._frame.collapsed:
            return
        if self._item.shape is Shape.STEPS:
            self._frame.rebuild()
        elif self._label is not None:
            self._label.text = displayable(self._item.blocks[-1].text)

    def destroy(self) -> None:
        """Let go of the callbacks, which refer back to this object and would keep the widget alive."""
        self._label = None
        self._frame.destroy()


def _copies_nothing(_text: str) -> bool:
    return False


def _tries_nothing(_problem: Problem) -> None:
    pass


class _TranscriptCanvas(Canvas):
    """Draws the items of the chat, in the current omni.ui container. ``width`` is for the folded lines.

    ``copy`` puts a text into the clipboard, and says whether it could.

    Below them there is room for the cards about problems, and for the card of a question, so that it is
    always the last thing, also when a notice comes while it waits.
    """

    def __init__(
        self,
        width: float,
        try_again: Callable[[Problem], None],
        on_fix: Callable[[Tab], None] | None,
        copy: Callable[[str], bool],
    ) -> None:
        self._try_again = try_again
        self._on_fix = on_fix
        self._copy = copy
        self._copied: _Text | None = None
        self._width = width
        self._drawn: dict[Item, _Text | _Fold] = {}
        self._card: ApprovalCard | None = None
        self.card_in_sight = True
        """Whether a line that comes above the card brings it into sight again. Not while the user reads."""
        self._emptied: asyncio.Handle | None = None
        self._place = ui.VStack()
        self._build()

    def _build(self) -> None:
        """Draw a chat with nothing in it, and its scroll."""
        with self._place:
            self._scroll = ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                identifier="lm_chat_transcript_scroll",
            )
        with self._scroll, _margins():
            content = cast(Any, ui.VStack(height=0, spacing=10))
        next_frame = cast(Any, omni.kit.app.get_app().next_update_async)
        self._into_sight = IntoSight(cast(Any, self._scroll), content, next_frame)
        with content:
            # Always there, and empty. With nothing visible in it, a stack keeps the room that it had, as that
            # of a card that is gone (LMCHAT-167).
            ui.VStack(height=0)
            self._column = ui.VStack(height=0, spacing=10, identifier="lm_chat_transcript")
            self.problems = ProblemCards(self._try_again, self._on_fix, self._bring_problem)
            self._card_room = ui.VStack(height=0, visible=False)

    def clear(self) -> None:
        """See ``Canvas.clear``. If nothing else comes, the chat gets a new scroll (``_start_again``)."""
        self._column.clear()
        self._column.visible = False  # else omni.ui may keep the room of what was there
        for drawn in self._drawn.values():
            drawn.destroy()
        self._drawn.clear()
        self._copied = None
        if self._emptied is None:
            self._emptied = asyncio.get_event_loop().call_soon(self._start_again)

    def _start_again(self) -> None:
        """Draw the empty chat anew, with the cards about problems that are still there.

        After a click on New, there was nothing in the chat, but omni.ui still let the user scroll as far as
        in the one before (LMCHAT-167). A new scroll has nothing to keep. It does not come at once, as in
        ``ProblemCards.show``: omni.ui is still drawing when a click comes.
        """
        self._emptied = None
        if self._drawn or self._card is not None:
            return
        problems = self.problems.shown
        self._into_sight.stop()
        self.problems.destroy()
        self._place.clear()
        self._build()
        if problems:
            self.problems.show(problems)

    def add(self, item: Item) -> None:
        """See ``Canvas.add``."""
        self._column.visible = True
        with self._column:
            drawn = _Fold(item, self._width) if item.folds else _Text(item, self._on_copy)
        self._drawn[item] = drawn
        if self._card is None:
            (self.problems if self.problems.shown else drawn).scroll_here()
        elif self.card_in_sight:
            self._into_sight.bring(self._card.widget, TooHigh.START)

    def changed(self, item: Item) -> None:
        """See ``Canvas.changed``."""
        self._drawn[item].changed()

    def _bring_problem(self, card: Drawn, too_high: TooHigh) -> None:
        """Scroll to the card of a problem. A question comes first, unless the user unfolds the details."""
        if self._card is None or too_high is TooHigh.STAY:
            self._into_sight.bring(card, too_high)
        elif self.card_in_sight:
            self._into_sight.bring(self._card.widget, TooHigh.START)

    def _on_copy(self, drawn: _Text) -> None:
        if not self._copy(drawn.message):
            return
        if self._copied is not None:
            self._copied.mark_copied(False)
        drawn.mark_copied(True)
        self._copied = drawn

    def destroy(self) -> None:
        """Take everything away, and let go of the callbacks, which refer to the window."""
        self._into_sight.stop()
        self.hide_card()
        self.problems.destroy()
        self.clear()
        if self._emptied is not None:
            self._emptied.cancel()
            self._emptied = None
        self._copy, self._try_again, self._on_fix = _copies_nothing, _tries_nothing, None

    def set_width(self, width: float) -> None:
        """Fit the folded lines in ``width``. The other texts take more lines, or fewer, in the next frames.

        So the cards about problems stay in sight, if they are there. That of a question does it by itself.
        """
        self._width = width
        for drawn in self._drawn.values():
            drawn.set_width(width)
        self.keep_problems()

    def keep_problems(self) -> None:
        """Something takes room from the chat, or gives it back, in the next frames.

        The cards about problems stay in sight, if they are there now. The user may be reading above them.
        """
        ends_in_sight = self._scroll.scroll_y_max - self._scroll.scroll_y <= _EDGE
        if self._card is None and self.problems.shown and (ends_in_sight or self._into_sight.busy):
            self.problems.scroll_here()

    def texts(self, item: Item) -> list[str]:
        """The text of each block of ``item``, as shown now."""
        return self._drawn[item].texts()

    @property
    def card(self) -> ApprovalCard | None:
        """The card of the question that is open."""
        return self._card

    def show_card(self, question: Question, approval: WindowApproval, width: float) -> None:
        """Draw the card, ``width`` points wide, and scroll to its start."""
        self.hide_card()
        self._card_room.visible = True
        with self._card_room:
            self._card = ApprovalCard(question, approval, width)
        self.card_in_sight = True
        self._card.scroll_here(end=False)

    def hide_card(self) -> None:
        """Take the card away."""
        card, self._card = self._card, None
        if card is not None:
            self._into_sight.stop()
            card.destroy()
        self._card_room.visible = False
        self._card_room.clear()

    def sight(self) -> Sight:
        """Where the card is, if the window shows the chat."""
        if self._card is None:
            return Sight(None)
        below = cast(float, self._scroll.scroll_y_max - self._scroll.scroll_y)
        room = cast(float, self._scroll.computed_height)
        return Sight(self._card.place, below=below, height=self._card.height, room=room)


class ChatWindow(ChatView, QuestionView):
    """The ``LM Chat`` window: the chat, and the settings in its place while the user is there.

    The chat has the header, the saved chats, the transcript, the status, the prompt, Send and Stop.
    ``approval`` asks the user in this window. Without ``settings`` there is no gear, the header does not name
    the model, and the card of a problem has no "Open settings".
    """

    _window: ui.Window | None  # None after ``destroy``

    def __init__(
        self,
        controller: ChatController,
        *,
        approval: WindowApproval | None = None,
        settings: SettingsController | None = None,
    ) -> None:
        self._controller = controller
        self._prompt = ui.SimpleStringModel("")
        self._filter = ui.SimpleStringModel("")
        self._sessions: tuple[SessionSummary, ...] = ()
        self._current_id = ""
        self._listed: tuple[str, ...] = ()
        self._armed_delete: str | None = None
        self._shown: tuple[SessionSummary, ...] = ()
        self._rows: list[tuple[ui.Button, str, float]] = []  # each with its whole text, and what is around it
        self._chats: ui.VStack | None = None
        self._export_row: ui.HStack | None = None  # with the path of the last export
        self._import_box: ui.VStack | None = None
        self._exported = ui.SimpleStringModel("")
        self._to_import = ui.SimpleStringModel("")
        self._session_list: ui.Frame | None = None
        self._model = ""
        self._pill: ui.Button | None = None
        self._approval = approval
        self._status_text = ""
        self._chats_were_open = False  # when the question came up
        self._visibility_fn: Callable[[], None] | None = None
        self._window = window = ui.Window(
            WINDOW_TITLE,
            width=_WIDTH,
            height=640,
            padding_x=0,
            padding_y=0,
            # Folded into its title bar, it would count as visible, and a question would wait unseen.
            flags=ui.WINDOW_FLAGS_NO_COLLAPSE,
        )
        self._width = cast(float, window.width)
        window.frame.set_style(WINDOW_STYLE)
        self._settings: SettingsPage | None = None
        self._settings_frame: ui.Frame | None = None
        if settings is not None:
            self._settings = SettingsPage(settings, self._width, self.close_settings)
        on_fix = None if settings is None else self.open_settings
        with window.frame, ui.ZStack(style=STYLE):
            self._chat_page = ui.VStack(spacing=6, identifier="lm_chat_page")
            with self._chat_page:
                self._build_header()
                if controller.sessions is not None:
                    self._build_saved_chats()
                self._canvas = _TranscriptCanvas(
                    self._width - _AROUND_FOLD, self._on_try_again, on_fix, self._on_copy
                )
                self._build_discard_offer()
                self._build_approval_row()
                self._build_status()
                self._build_prompt()
            if self._settings is not None:  # omni.ui calls ``build`` when the frame can first be seen
                self._settings_frame = ui.Frame(visible=False, build_fn=self._settings.build)
        self._plan = TranscriptPlan(self._canvas)
        window.set_width_changed_fn(self._on_width_changed)
        window.set_visibility_changed_fn(self._on_visibility_changed)
        self._filter_sub: int | None = self._filter.add_value_changed_fn(self._on_filter_changed)
        self._prompt_sub: int | None = self._prompt.add_value_changed_fn(self._on_prompt_changed)
        controller.bind_view(self)
        if approval is not None:
            approval.bind_view(self)

    def _build_header(self) -> None:
        with ui.VStack(height=0):
            self._build_bar()
            self._other_ais = ui.ZStack(height=26, visible=False)
            with self._other_ais:
                ui.Rectangle(name="bar")
                with ui.HStack():
                    ui.Spacer(width=_MARGIN - _GAP)
                    self._other_ais_text = ui.Button(
                        OTHER_AIS_ON,
                        name="bar",
                        width=_OTHER_AIS_WIDTH,
                        tooltip=_OTHER_AIS_TIPS[OTHER_AIS_ON],
                        identifier="lm_chat_other_ais",
                        clicked_fn=partial(self.open_settings, Tab.MCP),
                    )
                    ui.Spacer()

    def _build_bar(self) -> None:
        with ui.ZStack(height=40):
            ui.Rectangle(name="bar")
            with ui.HStack(spacing=_GAP):
                ui.Spacer(width=_MARGIN - _GAP)
                self._title = ui.Label("LM Chat", name="title", width=0)
                self._waiting = ui.Label(
                    WAITING_TITLE, name="waiting", width=0, visible=False, identifier="lm_chat_waiting"
                )
                if self._settings is not None:
                    self._pill = ui.Button(
                        "",
                        name="pill",
                        width=0,
                        identifier="lm_chat_model",
                        clicked_fn=partial(self.open_settings, Tab.MODEL),
                    )
                ui.Spacer()
                if self._controller.sessions is not None:
                    ui.Button(
                        "Chats",
                        name="bar",
                        width=_CHATS_WIDTH,
                        identifier="lm_chat_chats",
                        clicked_fn=self._on_chats,
                    )
                ui.Button(
                    "New",
                    name="bar",
                    width=_NEW_WIDTH,
                    tooltip="New chat",
                    identifier="lm_chat_new",
                    clicked_fn=self._on_new_chat,
                )
                if self._settings is not None:
                    ui.Button(
                        "",
                        name="bar",
                        width=_GEAR_WIDTH,
                        image_url=SETTINGS_ICON,
                        image_width=18,
                        image_height=18,
                        tooltip="Settings",
                        identifier="lm_chat_settings",
                        clicked_fn=self.open_settings,
                    )

    def _build_saved_chats(self) -> None:
        self._chats = panel = ui.VStack(height=0, visible=False, identifier="lm_chat_saved_chats")
        with panel, _margins(), ui.VStack(height=0, spacing=_GAP):
            with ui.HStack(height=0, spacing=_GAP):
                ui.Label("Filter", width=40)
                ui.StringField(self._filter, identifier="lm_chat_session_filter")
                ui.Button("Refresh", width=70, identifier="lm_chat_refresh", clicked_fn=self._on_refresh)
            with ui.ScrollingFrame(
                height=ui.Pixel(140),
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
            ):
                # A Frame rebuilds on the next layout: the rows can be replaced from a click on one of them,
                # which clearing a container inside its own event cannot do.
                self._session_list = ui.Frame(height=0, build_fn=self._build_session_rows)
            with ui.HStack(height=0, spacing=_GAP):
                ui.Button(
                    "Export this chat",
                    width=_EXPORT_WIDTH,
                    tooltip="Write the open chat to a file, to keep it or to open it on another computer",
                    identifier="lm_chat_export",
                    clicked_fn=self._on_export,
                )
                ui.Button(
                    "Import a chat",
                    width=_IMPORT_WIDTH,
                    tooltip="Add the chat of an exported file",
                    identifier="lm_chat_import",
                    clicked_fn=self._on_import,
                )
                ui.Spacer()
            self._build_export_row()
            self._build_import_box()

    def _build_export_row(self) -> None:
        self._export_row = row = ui.HStack(height=0, spacing=_GAP, visible=False)
        with row:
            ui.StringField(
                self._exported,
                read_only=True,
                tooltip="Where the exported chat is. Select the path to copy it",
                identifier="lm_chat_exported",
            )
            ui.Button(
                "Open folder",
                width=_FOLDER_WIDTH,
                identifier="lm_chat_open_folder",
                clicked_fn=self._controller.show_exports,
            )

    def _build_import_box(self) -> None:
        self._import_box = box = ui.VStack(height=0, spacing=_GAP, visible=False)
        with box:
            ui.Label(IMPORT_HINT, name="notice", word_wrap=True, height=0)
            with ui.HStack(height=0, spacing=_GAP):
                ui.StringField(self._to_import, identifier="lm_chat_import_path")
                ui.Button(
                    "Import",
                    width=_CONFIRM_WIDTH,
                    identifier="lm_chat_import_file",
                    clicked_fn=self._on_import_file,
                )
                ui.Button("Cancel", width=_CANCEL_WIDTH, clicked_fn=self._on_import)

    def _build_discard_offer(self) -> None:
        # Below the transcript, which gives up the room.
        self._discard_offer = ui.VStack(height=0, visible=False)
        with self._discard_offer, _margins(), ui.ZStack(height=0):
            ui.Rectangle(name="ask")
            with ui.VStack(height=0):
                ui.Spacer(height=_MARGIN)
                with _margins(), ui.VStack(height=0, spacing=8):
                    self._discard_text = ui.Label(
                        "",
                        name="ask",
                        height=0,
                        word_wrap=True,
                        hide_text_after_hash=False,
                        identifier="lm_chat_discard_text",
                    )
                    with ui.HStack(height=0, spacing=8):
                        ui.Spacer()
                        ui.Button(
                            "Keep this chat",
                            name="approve",
                            width=106,
                            identifier="lm_chat_keep",
                            clicked_fn=self._controller.withdraw_discard,
                        )
                        ui.Button(
                            DISCARD_LABEL,
                            name="deny",
                            width=150,
                            identifier="lm_chat_discard",
                            clicked_fn=self._on_discard,
                        )
                ui.Spacer(height=_MARGIN)

    def _build_approval_row(self) -> None:
        self._approval_row = ui.HStack(
            height=0, spacing=8, visible=False, identifier="lm_chat_session_approval"
        )
        with self._approval_row:
            ui.Spacer(width=_MARGIN - 8)
            ui.Label("Stage changes run without asking.", name="notice", word_wrap=True)
            ui.Button(
                "Ask again",
                width=90,
                identifier="lm_chat_ask_again",
                clicked_fn=self._controller.ask_again,
            )
            ui.Spacer(width=_MARGIN - 8)

    def _build_status(self) -> None:
        with _margins(), ui.HStack(height=0, spacing=8):
            self._status = ui.Label(
                "",
                name="status",
                height=0,
                word_wrap=True,
                hide_text_after_hash=False,
                identifier="lm_chat_status",
            )
            self._show_it = ui.Button(
                "Show it",
                width=_SHOW_WIDTH,
                height=24,
                visible=False,
                tooltip="Go to the question",
                identifier="lm_chat_show_question",
                clicked_fn=self._on_show_question,
            )

    def _build_prompt(self) -> None:
        with ui.ZStack(height=0):
            ui.Rectangle(name="bar")
            with ui.VStack(height=0):
                ui.Spacer(height=_MARGIN)
                with ui.HStack(height=ui.Pixel(72), spacing=8):
                    ui.Spacer(width=2)
                    with ui.ZStack():
                        ui.Rectangle(name="prompt")
                        # Behind the field, which has no background: the field gets the clicks, and omni.ui
                        # would draw a multiline one over it anyway.
                        self._hint = ui.Label(PROMPT_HINT, name="hint", alignment=ui.Alignment.LEFT_TOP)
                        ui.StringField(
                            self._prompt, multiline=True, name="prompt", identifier="lm_chat_prompt"
                        )
                    with ui.VStack(width=64):
                        self._stop = ui.Button(
                            "Stop",
                            height=34,
                            visible=False,
                            identifier="lm_chat_stop",
                            clicked_fn=self._on_stop,
                        )
                        ui.Spacer()
                        ui.Button(
                            "Send",
                            name="send",
                            height=34,
                            identifier="lm_chat_send",
                            clicked_fn=self._on_send,
                        )
                    ui.Spacer(width=2)
                ui.Spacer(height=_MARGIN)

    def prompt_text(self) -> str:
        """Text in the prompt field."""
        text: str = self._prompt.get_value_as_string()
        return text

    def set_prompt_text(self, text: str) -> None:
        """Replace the text in the prompt field."""
        self._prompt.set_value(text)

    def hint_shown(self) -> bool:
        """True while the prompt says what it is for, because it is empty."""
        shown: bool = self._hint.visible
        return shown

    def session_filter(self) -> str:
        """Text of the saved-chats filter."""
        text: str = self._filter.get_value_as_string()
        return text

    def set_session_filter(self, text: str) -> None:
        """Replace the text of the saved-chats filter."""
        self._filter.set_value(text)

    def transcript(self) -> tuple[tuple[str, str], ...]:
        """``(kind, text)`` of every block, as shown now, or as it would be if its line were unfolded."""
        return tuple(
            (block.kind, text)
            for item in self._plan.items
            for block, text in zip(item.blocks, self._canvas.texts(item), strict=True)
        )

    def saved_chats_shown(self) -> bool:
        """True while the list of saved chats is open."""
        shown: bool = self._chats is not None and self._chats.visible
        return shown

    def exported_path(self) -> str:
        """The path that the window shows after an export; empty when it shows none."""
        text: str = self._exported.get_value_as_string()
        return text if self._export_row is not None and self._export_row.visible else ""

    def import_shown(self) -> bool:
        """True while the window asks for the file to import."""
        shown: bool = self._import_box is not None and self._import_box.visible
        return shown

    def import_path(self) -> str:
        """Text in the field for the file to import."""
        text: str = self._to_import.get_value_as_string()
        return text

    def set_import_path(self, text: str) -> None:
        """Replace the text in the field for the file to import."""
        self._to_import.set_value(text)

    def listed_sessions(self) -> tuple[str, ...]:
        """Ids of the saved sessions the list shows now, in order."""
        return self._listed

    def discard_offer(self) -> str:
        """The text next to "Discard and continue"; empty when it is not on offer."""
        text: str = self._discard_text.text
        return text

    def session_approval_shown(self) -> bool:
        """True while the window says that stage changes run without asking."""
        shown: bool = self._approval_row.visible
        return shown

    def stop_shown(self) -> bool:
        """True while the window offers Stop."""
        shown: bool = self._stop.visible
        return shown

    def status_text(self) -> str:
        """The status line, as shown now."""
        text: str = self._status.text
        return text

    def question_ready(self) -> bool:
        """True while a click on the buttons of a question counts."""
        card = self._canvas.card
        return card is not None and card.ready

    def way_back_shown(self) -> bool:
        """True while the window offers to go back to the question."""
        shown: bool = self._show_it.visible
        return shown

    def settings_shown(self) -> bool:
        """True while the settings are in the place of the chat."""
        shown: bool = self._settings_frame is not None and self._settings_frame.visible
        return shown

    def other_ais_shown(self) -> bool:
        """True while the chat says how the server for other AIs is, because it is on."""
        shown: bool = self._other_ais.visible
        return shown

    def open_settings(self, tab: Tab | None = None) -> None:
        """Turn the window to the settings, at ``tab`` if given. The chat goes on behind them."""
        if self._settings is not None:
            self._settings.open(tab)
            self._turn_to_settings(True)

    def close_settings(self) -> None:
        """Turn the window to the chat. What was changed and not applied is there the next time."""
        self._leave_settings()

    def show_other_ais(self, on: bool, failed: bool = False) -> None:
        """Say whether other AIs can reach the open stage: a server that is on must be seen.

        ``failed``: it is on in the settings, and does not run.
        """
        text = OTHER_AIS_FAILED if failed else OTHER_AIS_ON
        button, width = self._other_ais_text, _OTHER_AIS_FAILED_WIDTH if failed else _OTHER_AIS_WIDTH
        button.text, button.tooltip, button.width = text, _OTHER_AIS_TIPS[text], ui.Pixel(width)
        self._other_ais.visible = on
        self._canvas.keep_problems()

    def shown(self) -> bool:
        """True unless the user closed the window. It is also true behind another tab."""
        shown: bool = self._window is not None and self._window.visible
        return shown

    def in_sight(self) -> bool:
        """Whether the user can see the window: ``shown``, and not behind another tab."""
        if self._window is None or not self._window.visible:
            return False
        behind: bool = self._window.docked and not self._window.selected_in_dock
        return not behind

    def show(self) -> None:
        """Make the window visible and focused."""
        if self._window is not None:
            self._window.visible = True
            self._window.focus()
        self._on_visibility_changed(True)

    def hide(self) -> None:
        """Hide the window, as its close button does: no to an open question, and out of the settings."""
        if self._window is not None:
            self._window.visible = False
        self._on_visibility_changed(False)

    def on_visibility(self, call: Callable[[], None] | None) -> None:
        """Run ``call`` whenever the window is shown or hidden, also when it already was. None: nothing."""
        self._visibility_fn = call

    def destroy(self) -> None:
        """Detach from the controller and release the window.

        Omniverse goes on listing a window while something refers to it, also after its ``destroy``, and as
        open once another one has its title, as when LM Chat is turned off and on. So this lets go of it at
        once, whoever still refers to this object. What is in the window lets go of
        this object too: in a circle, both would stay until Python looks for circles, which can take long.
        """
        self._controller.bind_view(None)
        if self._approval is not None:
            self._approval.bind_view(None)
        # These callbacks refer back to this object; left in place, they keep the window alive.
        if self._filter_sub is not None:
            self._filter.remove_value_changed_fn(self._filter_sub)
            self._filter_sub = None
        if self._prompt_sub is not None:
            self._prompt.remove_value_changed_fn(self._prompt_sub)
            self._prompt_sub = None
        self._plan.clear()
        self._canvas.destroy()
        self._rows.clear()
        if self._settings is not None:
            self._settings.destroy()
            self._settings = None
        if self._settings_frame is not None:
            self._settings_frame.destroy()
            self._settings_frame = None
        self._chats = None
        self._export_row = None
        self._import_box = None
        self._session_list = None
        self._pill = None
        window, self._window = self._window, None
        if window is not None:
            window.destroy()

    # ChatView

    def set_status(self, text: str) -> None:
        """See ``ChatView.set_status``."""
        self._status_text = text
        self._show_status()

    def turn_started(self, user_text: str, *, again: bool = False) -> None:
        """See ``ChatView.turn_started``. The oldest turns make room for this one if there are too many."""
        self._plan.turn_started(user_text, again=again)

    def message_not_sent(self, user_text: str, reason: str) -> None:
        """See ``ChatView.message_not_sent``. The text goes before what was typed meanwhile."""
        typed = self.prompt_text()
        text = displayable(user_text)
        self.set_prompt_text(f"{text}\n{typed}" if typed.strip() else text)

    def show_event(self, event: AgentEvent) -> None:
        """See ``ChatView.show_event``."""
        self._plan.show_event(event)

    def turn_stopped(self) -> None:
        """See ``ChatView.turn_stopped``."""
        self._plan.turn_stopped()

    def turn_failed(self, message: str) -> None:
        """See ``ChatView.turn_failed``."""
        self._plan.turn_failed(message)

    def show_notice(self, text: str) -> None:
        """See ``ChatView.show_notice``."""
        self._plan.notice(text)

    def show_messages(self, messages: Sequence[Message]) -> None:
        """See ``ChatView.show_messages``."""
        self._plan.show_messages(messages)

    def show_sessions(self, sessions: Sequence[SessionSummary], current_id: str) -> None:
        """See ``ChatView.show_sessions``."""
        self._sessions = tuple(sessions)
        self._current_id = current_id
        if self._armed_delete not in {s.id for s in self._sessions}:
            self._armed_delete = None
        self._render_sessions()

    def show_discard_offer(self, text: str) -> None:
        """See ``ChatView.show_discard_offer``."""
        self._discard_text.text = displayable(text)
        self._discard_offer.visible = bool(text)
        self._canvas.keep_problems()

    def show_session_approval(self, active: bool) -> None:
        """See ``ChatView.show_session_approval``."""
        self._approval_row.visible = active
        self._canvas.keep_problems()

    def show_model(self, description: str) -> None:
        """See ``ChatView.show_model``."""
        self._model = displayable(description)
        self._fit_model()

    def show_busy(self, busy: bool) -> None:
        """See ``ChatView.show_busy``."""
        self._stop.visible = busy

    def show_problems(self, problems: Sequence[Problem]) -> None:
        """See ``ChatView.show_problems``."""
        self._canvas.problems.show(problems)

    # QuestionView

    def show_question(self, question: Question) -> None:
        """See ``QuestionView.show_question``."""
        if self._approval is None:
            raise RuntimeError("a question for a window that has no gate")
        self._leave_settings(typed_stays=True)  # it was not the user who left
        self._canvas.show_card(question, self._approval, self._width - _AROUND_CARD)
        self._show_waiting(True)
        self.show()

    def question_sight(self) -> Sight:
        """See ``QuestionView.question_sight``."""
        if self._window is None or not self.shown():  # this is what its close button does
            return Sight(None, closed=True)
        size = cast(float, self._window.width), cast(float, self._window.height)
        return Sight(None) if self.settings_shown() else replace(self._canvas.sight(), window=size)

    def update_question(self, *, ready: bool, out_of_sight: bool) -> None:
        """See ``QuestionView.update_question``."""
        if self._canvas.card is not None:
            self._canvas.card.set_ready(ready)
        self._canvas.card_in_sight = not out_of_sight
        self._show_it.visible = out_of_sight

    def scroll_to_question(self, *, end: bool) -> None:
        """See ``QuestionView.scroll_to_question``."""
        if self._canvas.card is not None:
            self._canvas.card.scroll_here(end=end)

    def hide_question(self) -> None:
        """See ``QuestionView.hide_question``."""
        self._canvas.hide_card()
        self._show_waiting(False)

    # Rendering

    def _turn_to_settings(self, to_settings: bool) -> None:
        self._chat_page.visible = not to_settings
        if self._settings_frame is not None:
            self._settings_frame.visible = to_settings

    def _leave_settings(self, *, typed_stays: bool = False) -> None:
        if self._settings is not None and self.settings_shown():
            self._settings.leave(typed_stays=typed_stays)
            self._turn_to_settings(False)

    def _show_waiting(self, waiting: bool) -> None:
        """Say in the header and in the status that the user has to answer, or stop saying it."""
        self._waiting.visible = waiting
        self._title.visible = not waiting
        if self._pill is not None:
            self._pill.visible = not waiting
        if self._settings is not None:
            self._settings.show_waiting(waiting)
        # Open, the list can leave no room for the card. It comes back as it was.
        if self._chats is not None:
            shown = self.saved_chats_shown()
            self._chats.visible = not waiting and (shown or self._chats_were_open)
            self._chats_were_open = waiting and shown
        self._show_it.visible = False
        self._show_status()

    def _show_status(self) -> None:
        asking = self._canvas.card is not None
        text = status_while_asking(self._status_text) if asking else self._status_text
        self._status.text = displayable(text)
        self._canvas.keep_problems()  # it can have more lines now

    def _fit_model(self) -> None:
        if self._pill is not None:  # its end says more than its middle: the size, or the version
            self._pill.text = fitted(self._model or NO_MODEL, self._width - _AROUND_MODEL, keep_end=True)

    def _render_sessions(self) -> None:
        if self._session_list is None:
            return
        self._shown = filter_sessions(self._sessions, self.session_filter())
        self._listed = tuple(s.id for s in self._shown)
        self._session_list.rebuild()

    def _build_session_rows(self) -> None:
        self._rows.clear()
        with ui.VStack(height=0, spacing=2, identifier="lm_chat_sessions"):
            if not self._shown:
                ui.Label(
                    "No saved chats." if not self._sessions else "No chat matches the filter.",
                    word_wrap=True,
                    height=0,
                )
            for summary in self._shown:
                self._build_session_row(summary)

    def _build_session_row(self, summary: SessionSummary) -> None:
        armed = summary.id == self._armed_delete
        text = displayable(describe_session(summary))
        others = _CONFIRM_WIDTH + _CANCEL_WIDTH + 2 * _GAP if armed else _DELETE_WIDTH + _GAP
        around = _AROUND_CHAT + others
        with ui.HStack(height=0, spacing=_GAP):
            button = ui.Button(
                fitted(text, self._width - around),
                name="current_session" if summary.id == self._current_id else "",
                tooltip=text,
                identifier=f"lm_chat_open_{summary.id}",
                clicked_fn=partial(self._controller.open_session, summary.id),
            )
            self._rows.append((button, text, around))
            if armed:
                ui.Button(
                    "Confirm",
                    width=_CONFIRM_WIDTH,
                    identifier=f"lm_chat_confirm_delete_{summary.id}",
                    clicked_fn=partial(self._on_confirm_delete, summary.id),
                )
                ui.Button("Cancel", width=_CANCEL_WIDTH, clicked_fn=partial(self._on_arm_delete, None))
            else:
                ui.Button(
                    "Delete",
                    width=_DELETE_WIDTH,
                    identifier=f"lm_chat_delete_{summary.id}",
                    clicked_fn=partial(self._on_arm_delete, summary.id),
                )

    # omni.ui callbacks (no running asyncio loop here)

    def _on_width_changed(self, width: float) -> None:
        if int(width / CHARACTER_PX) == int(self._width / CHARACTER_PX):
            return  # it comes for each step of a drag, and no text can change
        self._width = width
        self._fit_model()
        if self._settings is not None:
            self._settings.set_width(width)
        self._canvas.set_width(width - _AROUND_FOLD)
        for button, text, around in self._rows:
            button.text = fitted(text, width - around)

    def _on_visibility_changed(self, visible: bool) -> None:
        """The user closed the window: they left the settings, so no key and no token stays there.

        Nor a key that was typed before a question of the chat took their place. ``show`` and ``hide`` call
        this too, because omni.ui does not always do it when code changes the window. Twice does no harm.
        """
        if not visible and self._settings is not None:
            self._settings.leave()
            self._turn_to_settings(False)
        if self._visibility_fn is not None:
            self._visibility_fn()

    def _on_prompt_changed(self, _model: object) -> None:
        self._hint.visible = not self.prompt_text()

    def _on_send(self) -> None:
        if self._controller.submit(self.prompt_text()) is not None:
            self._prompt.set_value("")

    def _on_stop(self) -> None:
        self._controller.stop()

    def _on_try_again(self, problem: Problem) -> None:
        typed = self.prompt_text()
        left = self._controller.try_again(problem, typed)
        if left != typed:
            self.set_prompt_text(left)

    def _on_copy(self, text: str) -> bool:
        copied = _clipboard.copy(text)
        if not copied:  # after the click: its button is in the container that gets the notice
            asyncio.get_event_loop().call_soon(self.show_notice, NOT_COPIED)
        return copied

    def _on_show_question(self) -> None:
        if self._approval is not None:
            self._approval.lead_back()

    def _on_chats(self) -> None:
        if self._chats is not None:
            self._chats.visible = not self._chats.visible
            self._canvas.keep_problems()

    def _on_export(self) -> None:
        path = self._controller.export_chat()
        if self._export_row is not None:
            self._exported.set_value(displayable("" if path is None else str(path)))
            self._export_row.visible = path is not None
            self._canvas.keep_problems()

    def _on_import(self) -> None:
        self._controller.withdraw_discard()
        self._ask_for_a_file(not self.import_shown())

    def _on_import_file(self) -> None:
        if self._controller.import_chat(self.import_path()):
            self._ask_for_a_file(False)

    def _ask_for_a_file(self, ask: bool) -> None:
        self._to_import.set_value("")
        if self._import_box is not None:
            self._import_box.visible = ask
            self._canvas.keep_problems()

    def _on_new_chat(self) -> None:
        self._controller.new_chat()

    def _on_discard(self) -> None:
        self._controller.discard_and_continue()

    def _on_filter_changed(self, _model: object) -> None:
        self._controller.withdraw_discard()
        self._render_sessions()

    def _on_refresh(self) -> None:
        self._armed_delete = None
        self._controller.refresh_sessions()

    def _on_arm_delete(self, session_id: str | None) -> None:
        self._controller.withdraw_discard()
        self._armed_delete = session_id
        self._render_sessions()

    def _on_confirm_delete(self, session_id: str) -> None:
        self._armed_delete = None
        if not self._controller.delete_session(session_id):
            self._render_sessions()
