"""Prototype of the new terminal of LM Chat, with Textual, on the real session of the CLI."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable

from rich.markdown import Markdown as RichMarkdown
from rich.syntax import Syntax
from rich.text import Text
from rich.theme import Theme as RichTheme
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.theme import Theme
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalGate, ApprovalRequest
from orlandodorival.lm_chat.agent.approval import DecidedBy
from orlandodorival.lm_chat.agent.events import RoundStarted, ToolCallFinished, ToolCallStarted, TurnFinished
from orlandodorival.lm_chat.cli.terminal import clean, short
from orlandodorival.lm_chat.domain.events import ReasoningDelta, TextDelta
from orlandodorival.lm_chat.domain.tools import ToolEffect

# The colors of the window (kit/_theme.py)
LM = Theme(
    name="lm-chat", dark=True, primary="#58b3c0", secondary="#7fb2dd", accent="#58b3c0", warning="#e0b355",
    error="#ff7a7a", success="#8fd8a8", foreground="#e9eaec", background="#1c1e22", surface="#26282d",
    panel="#363940",
)
COMMANDS = [
    ("/undo", "take back the last turn: the stage and the conversation"),
    ("/save", "write the stage to its file, or to another one"),
    ("/status", "the model, the MCP servers and what is not saved"),
    ("/model", "choose another model"),
    ("/settings", "the same settings as the gear of the window"),
    ("/help", "the keys and the commands"),
    ("/quit", "end the session"),
]
PASTE_LINES, PASTE_CHARS = 8, 800
QUIET_S = 0.4


class Prompt(TextArea):
    """Where the user writes. Enter sends; Shift+Enter, Ctrl+J or a line that ends with a backslash go on."""

    class Sent(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self) -> None:
        super().__init__(id="prompt", placeholder="Ask about the stage, or / for commands", soft_wrap=True,
                         show_line_numbers=False, compact=True, highlight_cursor_line=False)
        self.pastes: list[str] = []
        self.last_key = 0.0

    async def _on_key(self, event: events.Key) -> None:
        menu = self.app.query_one(Menu)
        fast, self.last_key = event.time - self.last_key < 0.005, event.time
        if menu.display and event.key in ("up", "down", "tab", "enter"):
            event.stop(); event.prevent_default()
            if event.key in ("up", "down"):
                (menu.action_cursor_up if event.key == "up" else menu.action_cursor_down)()
            else:
                self.text = menu.chosen() + (" " if event.key == "tab" else "")
                self.move_cursor(self.document.end)
                if event.key == "enter":
                    self.send()
            return
        if event.key in ("shift+enter", "ctrl+j") or (event.key == "enter" and fast):
            event.stop(); event.prevent_default()
            self.insert("\n")
            return
        if event.key == "enter":
            event.stop(); event.prevent_default()
            self.send()
            return
        await super()._on_key(event)

    async def _on_paste(self, event: events.Paste) -> None:
        text = event.text.replace("\r\n", "\n").replace("\r", "\n")
        event.stop(); event.prevent_default()
        lines = text.count("\n") + 1
        if lines > PASTE_LINES or len(text) > PASTE_CHARS:
            self.pastes.append(text)
            what = f"{lines} lines" if lines > 1 else f"{len(text)} characters"
            text = f"[Pasted text {len(self.pastes)}: {what}]"
        self.insert(text)

    def send(self) -> None:
        text = self.text
        for number, paste in enumerate(self.pastes, 1):
            for what in (f"{paste.count(chr(10)) + 1} lines", f"{len(paste)} characters"):
                text = text.replace(f"[Pasted text {number}: {what}]", paste)
        if text.strip():
            self.pastes.clear()
            self.text = ""
            self.post_message(self.Sent(text.strip()))


class Menu(OptionList):
    can_focus = False

    def show(self, typed: str) -> None:
        found = [(name, what) for name, what in COMMANDS if name.startswith(typed)] if typed else []
        self.clear_options()
        self.display = bool(found) and typed not in ("",)
        for name, what in found:
            self.add_option(Option(Text.assemble((f"{name:<11}", "bold #58b3c0"), (what, "#b4b8c0")), id=name[1:]))
        if found:
            self.highlighted = 0

    def chosen(self) -> str:
        return "/" + str(self.get_option_at_index(self.highlighted or 0).id)


class Answer(Static):
    """An answer as one widget: a widget for each paragraph makes a long chat slow."""

    EVERY_S = 0.08

    def __init__(self) -> None:
        super().__init__(classes="answer")
        self.said, self.drawn, self.due = "", "", False

    def write(self, piece: str) -> None:
        self.said += piece
        if not self.due:
            self.due = True
            self.set_timer(self.EVERY_S, self.draw)

    def draw(self) -> None:
        self.due = False
        if self.drawn != self.said:
            self.drawn = self.said
            self.update(RichMarkdown(self.said, code_theme="github-dark", hyperlinks=False))


class Fold(Static):
    """A line that unfolds: the steps of the model."""

    def __init__(self) -> None:
        super().__init__(classes="fold")
        self.title, self.open, self.count = "", False, 0
        self.details: list[tuple[str, str]] = []

    def draw(self) -> None:
        text = Text(f"{'▾' if self.open else '▸'} {self.title}", "#b4b8c0")
        for detail, style in self.details if self.open else ():
            text.append("\n" + detail, style)
        self.update(text)

    def toggle(self) -> None:
        self.open = not self.open
        self.draw()

    @on(events.Click)
    def clicked(self) -> None:
        self.toggle()


class Ask(Vertical):
    """A question about one call. No key counts until nothing was typed for a moment."""

    can_focus = True
    BINDINGS = [Binding(key, f"answer('{what}')") for key, what in
                (("y", "yes"), ("n", "no"), ("a", "all"), ("escape", "no"))] + [
                Binding("left", "move(-1)"), Binding("right", "move(1)"), Binding("enter", "choose")]

    def __init__(self, request: ApprovalRequest, future: asyncio.Future[str]) -> None:
        super().__init__(id="ask")
        self.request, self.future = request, future
        self.choices = ["no", "yes", *(["all"] if request.effect is ToolEffect.WRITE and not request.must_ask else [])]
        self.at = 0
        self.last = time.monotonic()
        self.armed = False

    def compose(self) -> ComposeResult:
        request = self.request
        code = json.loads(request.arguments_json).get("code") if request.tool_name == "run_python" else None
        if code is not None:
            yield Static(Text("Run this Python code?"), classes="title")
            yield Static(Text("run_python: it runs with all your user's rights, and LM Chat always asks."), classes="what")
            body = Syntax(clean(code).rstrip("\n"), "python", theme="github-dark", line_numbers=True, word_wrap=True,
                          background_color="#1c1e22")
        else:
            changes = [clean(change) for change in request.changes()]
            count = f"{len(changes)} change{'s' if len(changes) != 1 else ''}"
            yield Static(Text(f"Approve {count}?" if changes else f"Approve {clean(request.tool_name)}?"), classes="title")
            yield Static(Text(f"{clean(request.tool_name)}: changes the open stage. All of it is one undo step."), classes="what")
            body = Text("\n").join(self.line(n, c) for n, c in enumerate(changes, 1)) if changes else Text(clean(request.text()))
        with VerticalScroll(classes="changes", can_focus=False):
            yield Static(body)
        yield Static(id="choices")

    @staticmethod
    def line(number: int, change: str) -> Text:
        text = Text(f"{number}. ", style="#b4b8c0")
        before, arrow, after = change.rpartition(" -> ")
        if arrow:
            text.append(before, "#e9eaec"); text.append(" → ", "#b4b8c0"); text.append(after, "bold #8fd8a8")
        else:
            text.append(change, "#e9eaec")
        return text

    def on_mount(self) -> None:
        self.draw()
        self.focus()
        self.set_interval(0.05, self.look)

    def look(self) -> None:
        if not self.armed and time.monotonic() - self.last > QUIET_S:
            self.armed = True
            self.draw()

    def draw(self) -> None:
        names = {"no": "No (n)", "yes": "Yes (y)", "all": "Yes to all stage changes (a)"}
        line = Text()
        for index, choice in enumerate(self.choices):
            style = ("bold #241c08 on #e0b355" if index == self.at else "#f5ecd8 on #56503f") if self.armed else "#8a8270 on #46412f"
            line.append(f" {names[choice]} ", style); line.append("  ")
        self.query_one("#choices", Static).update(line)

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, (events.Key, events.Paste)) and not self.armed:
            self.last = time.monotonic()
            if getattr(event, "key", "") != "ctrl+c":
                event.stop()
                return
        await super().on_event(event)

    def action_move(self, step: int) -> None:
        self.at = (self.at + step) % len(self.choices)
        self.draw()

    def action_choose(self) -> None:
        self.action_answer(self.choices[self.at])

    def action_answer(self, what: str) -> None:
        if self.armed and what in self.choices and not self.future.done():
            self.future.set_result(what)


class Gate(ApprovalGate):
    def __init__(self) -> None:
        self.app: Terminal | None = None
        self.all_writes = False

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        assert self.app is not None
        if self.all_writes and request.effect is ToolEffect.WRITE:
            request.tell(DecidedBy.SESSION)
            return ApprovalDecision.APPROVED
        answer = await self.app.ask(request)
        request.tell(DecidedBy.USER)
        self.all_writes = self.all_writes or answer == "all"
        return ApprovalDecision.DENIED if answer == "no" else ApprovalDecision.APPROVED


class Terminal(App[int]):
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+c", "interrupt", priority=True), Binding("ctrl+d", "leave", priority=True),
        Binding("ctrl+o", "unfold", priority=True), Binding("escape", "stop"),
        Binding("pageup", "page(-1)", priority=True), Binding("pagedown", "page(1)", priority=True),
    ]
    CSS = """
    Screen { background: #1c1e22; layers: base; }
    #talk { height: 1fr; padding: 1 2 0 2; scrollbar-size-vertical: 1; scrollbar-color: #43474f; scrollbar-background: #1c1e22; }
    .banner { border: round #3c4047; padding: 0 2; margin: 0 0 1 0; width: 100%; height: auto; }
    .you { background: #2d5a63; color: #f1f7f8; padding: 0 1; margin: 0 0 1 0; width: auto; max-width: 90%; }
    .fold { height: auto; margin: 0 0 1 0; }
    .answer { margin: 0 0 1 0; }
    .notice { color: #b4b8c0; margin: 0 0 1 0; }
    .problem { background: #40292c; color: #e9eaec; padding: 0 1; margin: 0 0 1 0; border-left: thick #ff7a7a; }
    #below { height: auto; dock: bottom; background: #1c1e22; padding: 0 1; }
    #ask { height: auto; background: #3d3524; border: round #e0b355; padding: 0 1; }
    #ask .title { text-style: bold; color: #f5ecd8; } #ask .what { color: #d9cfb8; margin: 0 0 1 0; }
    .changes { height: auto; max-height: 16; background: #1c1e22; padding: 0 1; margin: 0 0 1 0; }
    #menu { height: auto; max-height: 8; background: #26282d; border: none; padding: 0 1; display: none; }
    #menu > .option-list--option-highlighted { background: #363940; text-style: none; }
    #box { height: auto; border: round #58b3c0; padding: 0 1; }
    #box.off { border: round #3c4047; }
    #prompt { height: auto; max-height: 10; background: #1c1e22; border: none; padding: 0; }
    #status { height: 1; padding: 0 1; color: #b4b8c0; }
    """

    def __init__(self, session, gate: Gate, banner: Text, scene: str, driver=None) -> None:
        super().__init__(driver_class=driver)
        self.register_theme(LM)
        self.console.push_theme(RichTheme({
            "markdown.h1": "bold #7fd0db", "markdown.h2": "bold #7fd0db", "markdown.h3": "bold #7fd0db", "markdown.h4": "bold #7fd0db",
            "markdown.code": "#f0c987 on #2b2822", "markdown.item.number": "#58b3c0", "markdown.item.bullet": "#58b3c0",
            "markdown.table.header": "bold #58b3c0", "markdown.table.border": "#4a4f58", "markdown.link": "#7fb2dd", "markdown.link_url": "#8d929b",
        }))
        self.theme = "lm-chat"
        self.session, self.gate, self.banner, self.scene = session, gate, banner, scene
        gate.app = self
        self.turn: asyncio.Task | None = None
        self.started = 0.0
        self.doing = ""
        self.leaving = 0.0
        self.code_runs = False
        self.frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        self.transcript: list[str] = []

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="talk", can_focus=False):
            yield Static(self.banner, classes="banner")
        with Vertical(id="below"):
            yield Menu(id="menu")
            with Vertical(id="box"):
                yield Prompt()
            yield Static(id="status")

    def on_mount(self) -> None:
        self.query_one(Prompt).focus()
        self.set_interval(0.1, self.draw_status)

    # -- status
    def draw_status(self) -> None:
        now = time.monotonic()
        talk = self.query_one("#talk")
        if talk.max_scroll_y > 0 and not talk.is_anchored:
            talk.anchor()  # not before: it pins what fits in the view to its end
        if now < self.leaving:
            left = Text("Press Ctrl+C again to leave", "#ffc040")
        elif self.query("#ask"):
            left = Text("Waiting for you", "bold #e0b355")
        elif self.turn is not None:
            spin = self.frames[int(now * 10) % len(self.frames)]
            left = Text.assemble((f"{spin} {self.doing}", "#58b3c0"), (f"  {now - self.started:.0f} s · Esc to stop", "#b4b8c0"))
        else:
            left = Text("Ready", "#8fd8a8")
        unsaved = "changes not saved" if self.session.changed else "nothing to save"
        right = f"{self.session.model} · {self.scene} · {unsaved}"
        room = self.size.width - 4 - left.cell_len - len(right)
        if room < 2:
            right, room = unsaved, max(2, self.size.width - 4 - left.cell_len - len(unsaved))
        self.query_one("#status", Static).update(left + Text(" " * room) + Text(right, "#8d929b"))

    # -- the user
    @on(TextArea.Changed)
    def typed(self, event: TextArea.Changed) -> None:
        text = event.text_area.text
        self.query_one(Menu).show(text if text.startswith("/") and " " not in text and "\n" not in text else "")

    @on(Prompt.Sent)
    async def sent(self, event: Prompt.Sent) -> None:
        text = event.text
        if text.startswith("/"):
            await self.command(text)
        elif self.turn is None:
            self.turn = asyncio.create_task(self.run_turn(text))

    async def add(self, widget):
        talk = self.query_one("#talk")
        await talk.mount(widget)
        return widget

    async def notice(self, text: str, kind: str = "notice") -> None:
        self.transcript.append(clean(text))
        await self.add(Static(Text(clean(text)), classes=kind))

    async def command(self, text: str) -> None:
        if text == "/quit":
            self.exit(0)
        elif text == "/undo":
            await self.notice("Took back the last turn: the stage and the conversation." if self.session.undo() else "Nothing to undo.")
        else:
            await self.notice(f"{text}: only drawn in this prototype.")

    # -- a turn
    async def run_turn(self, text: str) -> None:
        self.started, self.doing = time.monotonic(), "Thinking"
        self.query_one("#box").add_class("off")
        self.transcript.append(f"> {clean(text)}")
        await self.add(Static(Text(clean(text)), classes="you"))
        fold: Fold | None = None
        stream = None
        said: list[str] = []
        try:
            async for event in self.session.run_turn(text):
                if isinstance(event, TextDelta):
                    if stream is None:
                        self.doing = "Writing"
                        stream = await self.add(Answer())
                        fold = None
                    piece = clean(event.text, emoji=True)
                    said.append(piece)
                    stream.write(piece)
                elif isinstance(event, ToolCallStarted):
                    if stream is not None:
                        stream.draw(); stream = None
                    if fold is None:
                        fold = await self.add(Fold())
                    fold.count += 1
                    writes = event.effect is not ToolEffect.READ
                    self.doing = "Changing the stage" if writes else "Reading the stage"
                    fold.title = f"{'Changed' if writes else 'Read'} the stage, {fold.count} step{'s' * (fold.count > 1)}"
                    self.code_runs = event.call.name == "run_python"
                    if self.code_runs:
                        fold.title = "Ran Python code"
                        fold.draw()
                        await asyncio.sleep(0.06)  # let the screen show it before the code holds the loop
                    fold.details.append((f"{clean(event.call.name)} {short(event.call.arguments_json, 200)}", "#7fb2dd"))
                    fold.draw()
                elif isinstance(event, ToolCallFinished):
                    self.code_runs = False
                    if fold is None:
                        fold = await self.add(Fold())
                    result = event.result
                    if result.is_error:
                        fold.title = f"{clean(result.tool_name)} did not run" if "denied" in result.content.lower() else f"{clean(result.tool_name)} failed"
                    fold.details.append((short(result.content, 220), "#ff7a7a" if result.is_error else "#8d929b"))
                    fold.draw()
                    self.doing = "Thinking"
                elif isinstance(event, TurnFinished) and event.error is not None:
                    await self.notice(f"Nobody answered at 127.0.0.1:1234: look at the address, and whether the server runs.\nYour message is still here: press ↑ to send it again. Details: {event.error.message}", "problem")
        except asyncio.CancelledError:
            await self.notice("Stopped. What changed so far stays; /undo takes it back.")
        finally:
            self.code_runs = False
            if stream is not None:
                stream.draw()
            self.transcript.append("".join(said))
            self.query_one("#box").remove_class("off")
            self.turn = None

    async def ask(self, request: ApprovalRequest) -> str:
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        card = Ask(request, future)
        await self.query_one("#below").mount(card, before="#menu")
        self.query_one("#box").display = False
        self.bell()
        try:
            return await future
        finally:
            await card.remove()
            self.query_one("#box").display = True
            self.query_one(Prompt).focus()

    # -- keys
    def action_interrupt(self) -> None:
        prompt = self.query_one(Prompt)
        if self.turn is not None:
            self.turn.cancel()
        elif prompt.text:
            prompt.text = ""
        elif time.monotonic() < self.leaving:
            self.exit(130)
        else:
            self.leaving = time.monotonic() + 2

    def stop_turn(self) -> None:
        if self.turn is not None:
            self.turn.cancel()

    def action_stop(self) -> None:
        self.stop_turn()

    def action_leave(self) -> None:
        if self.turn is None and not self.query_one(Prompt).text:
            self.exit(0)

    def action_unfold(self) -> None:
        folds = list(self.query(Fold))
        want = not all(fold.open for fold in folds)
        for fold in folds:
            fold.open = want
            fold.draw()

    def action_page(self, way: int) -> None:
        talk = self.query_one("#talk")
        (talk.scroll_page_up if way < 0 else talk.scroll_page_down)()


Run = Callable[[], int]
