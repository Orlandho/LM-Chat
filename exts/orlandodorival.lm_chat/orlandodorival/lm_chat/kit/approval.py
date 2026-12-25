# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``ApprovalGate`` that asks the user in an omni.ui prompt window.

Owner: work piece (d), kit and UI.

Rules (see ``agent.approval.ApprovalGate``):
    - The prompt shows the tool name, its effect and the ``Tool.preview`` summary. The
      raw arguments are in a collapsed section.
    - EXTERNAL calls always ask. Only WRITE prompts offer "remember for this session",
      which is off by default. EXTERNAL approvals are never remembered.
    - ``agent.approval.SessionApproval`` holds that opt-in and its rules: it ends with the
      stage and with the chat, and a request with a ``must_ask`` reason still asks. Its
      prompt says why, and does not offer again what the user already chose. It also has the
      setting ``stage_changes``, which can approve the same calls in every chat, or refuse every
      call that needs an approval without a prompt.
    - Closing the prompt, cancelling the waiting turn, or shutting the gate down counts
      as DENIED.
    - Requests are shown one at a time, in arrival order.
"""

from __future__ import annotations

import asyncio
import json

from omni import ui

from ..agent.approval import (
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    DecidedBy,
    SessionApproval,
)
from ..domain.tools import ToolEffect
from ._display import displayable

PROMPT_TITLE = "LM Chat: approve tool call"

_EFFECT_NOTES: dict[ToolEffect, str] = {
    ToolEffect.WRITE: "Changes the open stage. The whole batch is one undo step.",
    ToolEffect.EXTERNAL: (
        "May act beyond the stage, with every right of the Kit process (files, network, "
        "settings). Its output is untrusted data."
    ),
}

_STYLE = {
    "Label::title": {"font_size": 18},
    "Label::effect_write": {"color": 0xFF3FB0FF},
    "Label::effect_external": {"color": 0xFF4040FF},
}


def _pretty_arguments(arguments_json: str) -> str:
    """Indent the arguments for reading; invalid or too deeply nested JSON is shown as received."""
    try:
        return json.dumps(json.loads(arguments_json), indent=2, ensure_ascii=False)
    except (ValueError, RecursionError):
        return arguments_json


class _Prompt:
    """The omni.ui window for one request. Its future is resolved at most once.

    ``stage`` is the key of the stage that was open when the request arrived. ``opted_in``
    tells that WRITE calls are approved for the session, so only ``must_ask`` brought it here.
    """

    def __init__(
        self,
        request: ApprovalRequest,
        future: asyncio.Future[ApprovalDecision],
        *,
        stage: object,
        opted_in: bool,
    ) -> None:
        self.request = request
        self.stage = stage
        self._opted_in = opted_in
        self._future = future
        self._remember = ui.SimpleBoolModel(False)
        self._closing = False
        window = ui.Window(
            PROMPT_TITLE,
            width=560,
            height=0,
            auto_resize=True,
            flags=ui.WINDOW_FLAGS_NO_COLLAPSE | ui.WINDOW_FLAGS_NO_DOCKING,
            visibility_changed_fn=self._on_visibility_changed,
        )
        self._window = window
        with window.frame:
            self._build()

    def _build(self) -> None:
        """Build the prompt in the current omni.ui container."""
        request = self.request
        write = request.effect == ToolEffect.WRITE
        with ui.VStack(spacing=6, height=0, style=_STYLE):
            ui.Label(displayable(request.tool_name), name="title", hide_text_after_hash=False, height=0)
            ui.Label(
                f"Effect: {request.effect.value.upper()}. {_EFFECT_NOTES[request.effect]}",
                name=f"effect_{request.effect.value}",
                word_wrap=True,
                height=0,
            )
            if write and self._opted_in:
                ui.Label(
                    "Stage changes are approved for this session, but this one always asks: "
                    f"{displayable(request.must_ask)}.",
                    word_wrap=True,
                    hide_text_after_hash=False,
                    height=0,
                    identifier="lm_chat_approval_reason",
                )
            with ui.ScrollingFrame(height=ui.Pixel(180)):
                ui.Label(
                    displayable(request.summary),
                    word_wrap=True,
                    hide_text_after_hash=False,
                    identifier="lm_chat_approval_summary",
                )
            with ui.CollapsableFrame("Arguments", collapsed=True, height=0):
                ui.StringField(
                    ui.SimpleStringModel(displayable(_pretty_arguments(request.arguments_json))),
                    multiline=True,
                    read_only=True,
                    height=ui.Pixel(140),
                )
            if write and not self._opted_in:
                with ui.HStack(height=0, spacing=6):
                    ui.CheckBox(self._remember, width=20, identifier="lm_chat_approval_remember")
                    ui.Label("Approve stage changes for this session (this stage and chat only)")
            with ui.HStack(height=0, spacing=8):
                ui.Spacer()
                ui.Button(
                    "Deny",
                    width=100,
                    identifier="lm_chat_approval_deny",
                    clicked_fn=lambda: self.answer(ApprovalDecision.DENIED),
                )
                ui.Button(
                    "Approve",
                    width=100,
                    identifier="lm_chat_approval_approve",
                    clicked_fn=lambda: self.answer(ApprovalDecision.APPROVED),
                )

    @property
    def remember(self) -> bool:
        """True when the user ticked "remember for this session" (WRITE only)."""
        return self.request.effect == ToolEffect.WRITE and self._remember.get_value_as_bool()

    def answer(self, decision: ApprovalDecision) -> None:
        """Resolve this prompt's request. Later answers are ignored."""
        if not self._future.done():
            self._future.set_result(decision)

    def _on_visibility_changed(self, visible: bool) -> None:
        if not visible and not self._closing:
            self.answer(ApprovalDecision.DENIED)

    def destroy(self) -> None:
        """Close the window without answering again. Idempotent.

        The window reference is dropped too: a cancelled turn can keep this prompt alive
        (through its traceback), and the destroyed window would stay listed by
        ``ui.Workspace`` for as long as Python holds it.
        """
        window, self._window = self._window, None
        if window is None:
            return
        self._closing = True
        window.visible = False
        window.destroy()


class KitApprovalGate(ApprovalGate):
    """Asks the user in a prompt window; may remember WRITE approvals for the session."""

    def __init__(self, session: SessionApproval) -> None:
        self._lock = asyncio.Lock()
        self._prompt: _Prompt | None = None
        self._session = session
        self._closed = False

    @property
    def remembers_writes(self) -> bool:
        """True when WRITE calls run without a prompt on the open stage: the user, or the settings, say so."""
        return self._session.active

    @property
    def pending(self) -> ApprovalRequest | None:
        """The request the open prompt is asking about, if any."""
        return self._prompt.request if self._prompt else None

    def forget_session_approvals(self) -> None:
        """Ask again for every WRITE call from now on."""
        self._session.forget()

    def answer(self, decision: ApprovalDecision, *, remember: bool = False) -> None:
        """Answer the open prompt, as its buttons do. No-op when nothing is pending.

        ``remember`` applies to an approved WRITE request only.
        """
        prompt = self._prompt
        if prompt is None:
            return
        if remember and decision == ApprovalDecision.APPROVED and prompt.request.effect == ToolEffect.WRITE:
            self._session.remember(prompt.stage)
        prompt.answer(decision)

    def close(self) -> None:
        """Deny the open request and every later one, and close the prompt now.

        Used on shutdown: the waiting turn may never resume, so the prompt window is
        destroyed here rather than when ``request`` returns.
        """
        self._closed = True
        prompt = self._prompt
        self.answer(ApprovalDecision.DENIED)
        if prompt is not None:
            prompt.destroy()

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        stage = self._session.stage_key()  # now: the user can open another one while this waits
        async with self._lock:
            if self._closed:
                request.tell(DecidedBy.NOBODY)
                return ApprovalDecision.DENIED
            if (decided := self._session.decide(request)) is not None:
                return decided
            future: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
            prompt = _Prompt(request, future, stage=stage, opted_in=self._session.active)
            self._prompt = prompt
            try:
                decision = await future
                # ``close`` denies what is open: the user did not.
                request.tell(DecidedBy.NOBODY if self._closed else DecidedBy.USER)
            finally:
                self._prompt = None
                prompt.destroy()
            if decision == ApprovalDecision.APPROVED and prompt.remember:
                self._session.remember(prompt.stage)
            return decision
