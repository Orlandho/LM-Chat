# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the settings panel shows of the MCP server for the open stage: ``LiveController.state``, as rows."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from ._panel_page import Asked, Page
from .live import LiveController
from .panel_state import Kind, Row, Tone


def add_live_status(page: Page, live: LiveController) -> None:
    """Whether it runs, and who uses it."""
    state = live.state
    page.add(
        Row(
            "live.status",
            Kind.NOTE,
            help=state.status,
            tone=Tone.BAD if state.on and live.url is None else Tone.PLAIN,
        )
    )
    lines = ["Who is there:", *state.clients] if state.clients else []
    lines += ["Last calls:", *state.calls] if state.calls else []
    if lines:
        page.add(Row("live.activity", Kind.NOTE, help="\n".join(lines)))
    if state.refusals:
        again = page.button("live.ask_again", "Ask me again", live.ask_again)
        page.add(Row("live.refusals", Kind.NOTE, help=state.refusals, buttons=(again,)))


def add_live_setup(page: Page, live: LiveController, ask: Callable[[Asked], None]) -> None:
    """The lines for the other AIs, and the token that they need."""
    state, setup = live.state, live.state.setup
    page.add(Row("live.claude_code", Kind.COPY, "For Claude Code, in a terminal", value=setup.claude_code))
    page.add(Row("live.codex", Kind.COPY, "For Codex, in a terminal", value=setup.codex))
    page.add(Row("live.codex_token", Kind.COPY, "The token for Codex", setup.token_note, setup.codex_token))
    shown = state.token_is_shown
    show = page.button(
        "live.token",
        "Hide the token" if shown else "Show the token",
        partial(live.show_token, shown=not shown),
    )
    lost = "Every AI loses its connection, and you have to give it the new token."
    new = page.button(
        "live.new_token",
        "New token",
        partial(ask, Asked("live.token", lost, "Make a new token", live.new_token)),
    )
    warning = "The token opens the stage to every program that has it. Do not show it to anybody."
    page.add(Row("live.token", Kind.NOTE, help=warning, buttons=(show, new)))
