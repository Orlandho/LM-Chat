# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""End-to-end acceptance test of the real agent graph inside Kit.

The extension's ``DefaultServiceFactory`` builds the graph exactly as at startup
(``app.compose.build_services``: real ``ToolCallingAgentLoop``, real
``KitSceneGateway``, real ``KitPythonExecutor``, the extension's ``WindowApproval``),
with one stand-in: the provider, which replays scripted rounds and never opens a
network connection. The question is answered programmatically, except where a test
is about what its checkbox and its button do. Python is off (``allow_python``), except in
the tests of ``run_python``, although LM Chat comes with it on.

Flow under test: user message -> the provider asks for ``apply_scene_ops`` (create a
prim, set its transform) -> the WRITE approval gate -> the Kit scene gateway applies
the batch -> the tool result goes back to the provider -> final text.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TypeVar, cast

import omni.kit.app
import omni.kit.test
import omni.kit.undo
import omni.usd
from omni.kit import ui_test

from ...agent.approval import ApprovalDecision
from ...agent.tool_executor import DENIED_TEXT, SETTING_DENIED_TEXT, STAGE_CHANGED_TEXT
from ...app.settings import AppSettings, ProviderProfile, StageChanges, default_settings
from ...domain.events import Done, FinishReason, StreamEvent, TextDelta, ToolCallDelta
from ...domain.messages import Message, Role, ToolCall, ToolResult
from ...domain.scene import CreatePrim, SetTransform
from ...domain.tools import ToolEffect
from ...providers.base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig, ProviderKind
from ..extension import DefaultServiceFactory, LMChatExtension, get_extension
from ..scene_gateway import KitSceneGateway
from ..window import WINDOW_TITLE
from .test_smoke import wait_until_ready

_T = TypeVar("_T")

_APPROVE = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_approval_approve'"
_REMEMBER = f"{WINDOW_TITLE}//Frame/**/CheckBox[*].identifier=='lm_chat_approval_remember'"
_SUMMARY = f"{WINDOW_TITLE}//Frame/**/Label[*].identifier=='lm_chat_approval_summary'"
_BEFORE = f"{WINDOW_TITLE}//Frame/**/Label[*].identifier=='lm_chat_approval_before'"
_BOX = "/AcceptanceBox"
_BALL = "/AcceptanceBall"
_SCENE_OPS = (
    '{"ops": ['
    f'{{"action": "create_prim", "path": "{_BOX}", "prim_type": "Cube"}}, '
    f'{{"action": "set_transform", "path": "{_BOX}", "translate": [1, 2, 3]}}'
    "]}"
)
# Two Kit commands (create, then move): the executor's undo group must make them one step.
_PYTHON = (
    '{"code": "import omni.kit.commands\\n'
    "from pxr import Gf, Sdf\\n"
    f"omni.kit.commands.execute('CreatePrimWithDefaultXform', prim_path='{_BALL}', prim_type='Sphere')\\n"
    f"omni.kit.commands.execute('TransformPrimSRT', path=Sdf.Path('{_BALL}'), "
    "new_translation=Gf.Vec3d(4, 5, 6))\\n"
    f"ball = stage.GetPrimAtPath('{_BALL}')\\n"
    "print('created', ball.IsValid(), 'moved', tuple(ball.GetAttribute('xformOp:translate').Get()))\"}"
)


class ScriptedProvider(ChatProvider):
    """Replays one scripted round per request and records the requests. No network."""

    def __init__(self, rounds: Sequence[Sequence[StreamEvent]]) -> None:
        self._rounds = [tuple(events) for events in rounds]
        self.requests: list[ChatRequest] = []
        self.closed = False

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        self.requests.append(request)
        if not self._rounds:
            raise AssertionError("the scripted provider ran out of rounds")
        for event in self._rounds.pop(0):
            await asyncio.sleep(0)
            yield event

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        return (ModelInfo("scripted-model"),)

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        self.closed = True


def _tool_round(call: ToolCall) -> tuple[StreamEvent, ...]:
    delta = ToolCallDelta(0, call.id, call.name, call.arguments_json)
    return (delta, Done(Message.assistant(tool_calls=(call,)), FinishReason.TOOL_CALLS))


def _text_round(text: str) -> tuple[StreamEvent, ...]:
    return (TextDelta(text), Done(Message.assistant(text), FinishReason.STOP))


def _settings(*, python: bool = False) -> AppSettings:
    # The URL is never contacted: the provider factory below replaces the HTTP adapter.
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
    profile = ProviderProfile("Scripted", config, default_model="scripted-model")
    return AppSettings((profile,), "Scripted", allow_python=python)


def _undo_steps() -> int:
    stack = cast("Sequence[object]", omni.kit.undo.get_undo_stack())
    return sum(1 for entry in stack if getattr(entry, "level", None) == 0)


def _prim_exists(path: str) -> bool:
    stage = omni.usd.get_context().get_stage()
    valid: object = stage.GetPrimAtPath(path).IsValid()
    return valid is True


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


def _results_for(request: ChatRequest, call: ToolCall) -> list[ToolResult]:
    """Tool results for ``call`` sent in ``request`` (the chat history outlives one test)."""
    results = (m.tool_result for m in request.messages if m.tool_result is not None)
    return [result for result in results if result.call_id == call.id]


_APPROVED, _DENIED = ApprovalDecision.APPROVED, ApprovalDecision.DENIED
_WRITE, _EXTERNAL = ToolEffect.WRITE, ToolEffect.EXTERNAL


async def _wait_until(condition: Callable[[], bool], frames: int = 300) -> bool:
    app = omni.kit.app.get_app()
    for _ in range(frames):
        if condition():
            return True
        await app.next_update_async()
    return condition()


class TestAgentAcceptance(omni.kit.test.AsyncTestCase):
    """The real loop, gateway, executor and approval gate, driven by a scripted provider."""

    async def setUp(self) -> None:
        """Open a new stage and clear the undo stack."""
        await omni.usd.get_context().new_stage_async()
        omni.kit.undo.clear_stack()
        extension = get_extension()
        if extension is None:
            raise AssertionError("the LM-Chat extension is not running")
        self._extension: LMChatExtension = extension

    async def tearDown(self) -> None:
        """Leave no question or turn behind."""
        self._extension.approval.answer(ApprovalDecision.DENIED)
        self._extension.approval.forget_session_approvals()
        self._extension.controller.stop()
        task = self._extension.controller.task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def _connect(self, provider: ScriptedProvider, *, python: bool = False) -> None:
        settings = _settings(python=python)
        factory = DefaultServiceFactory(settings=settings, provider_factory=lambda _config: provider)
        await self._extension.connect(factory)
        controller = self._extension.controller
        self.assertTrue(controller.connected, controller.status)

    async def _run_turn(self, text: str, decision: ApprovalDecision, effect: ToolEffect, tool: str) -> None:
        turn = _require(self._extension.controller.submit(text), "turn task")
        approval = self._extension.approval
        self.assertTrue(await _wait_until(lambda: approval.pending is not None), "no question")
        pending = _require(approval.pending, "pending approval request")
        self.assertEqual((pending.tool_name, pending.effect), (tool, effect))
        approval.answer(decision)
        await asyncio.wait_for(turn, timeout=30)

    async def test_approved_scene_batch_applies_and_is_one_undo_step(self) -> None:
        """Create a prim and move it, approved: the prim exists, one undo removes both edits."""
        call = ToolCall("call-scene", "apply_scene_ops", _SCENE_OPS)
        provider = ScriptedProvider([_tool_round(call), _text_round("Created the box.")])
        await self._connect(provider)

        await self._run_turn("Make a box at (1, 2, 3)", _APPROVED, _WRITE, call.name)

        self.assertTrue(_prim_exists(_BOX))
        detail = KitSceneGateway().describe_prim(_BOX)
        self.assertEqual(detail.world_bbox, ((0.0, 1.0, 2.0), (2.0, 3.0, 4.0)))  # size-2 cube at (1, 2, 3)
        offered = {spec.name for spec in provider.requests[0].tools}
        self.assertTrue({"apply_scene_ops", "describe_prim"} <= offered, sorted(offered))
        # The tool result went back to the provider, then the final text ended the turn.
        self.assertEqual(len(provider.requests), 2)
        results = _results_for(provider.requests[1], call)
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].is_error, results[0].content)
        history = self._extension.controller.history
        self.assertEqual(history[-1], Message.assistant("Created the box."))
        roles = [m.role for m in history[-4:]]
        self.assertEqual(roles, [Role.USER, Role.ASSISTANT, Role.TOOL, Role.ASSISTANT])

        self.assertEqual(_undo_steps(), 1)
        omni.kit.undo.undo()
        self.assertFalse(_prim_exists(_BOX))

    async def test_denied_scene_batch_changes_nothing(self) -> None:
        """A DENIED approval: no prim, no undo step, an error result back to the model."""
        call = ToolCall("call-denied", "apply_scene_ops", _SCENE_OPS)
        provider = ScriptedProvider([_tool_round(call), _text_round("Understood, nothing changed.")])
        await self._connect(provider)

        await self._run_turn("Make a box", _DENIED, _WRITE, call.name)

        self.assertFalse(_prim_exists(_BOX))
        self.assertEqual(_undo_steps(), 0)
        results = _results_for(provider.requests[1], call)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].is_error)
        self.assertEqual(results[0].content, DENIED_TEXT)

    async def test_the_setting_that_denies_refuses_a_change_without_a_question(self) -> None:
        """``stage_changes`` ``deny-all``: nothing changes, and the model and the window say why."""
        call = ToolCall("call-refused", "apply_scene_ops", _SCENE_OPS)
        provider = ScriptedProvider([_tool_round(call), _text_round("Your settings refuse it.")])
        settings = replace(_settings(), stage_changes=StageChanges.DENY_ALL)
        factory = DefaultServiceFactory(settings=settings, provider_factory=lambda _config: provider)
        await self._extension.connect(factory)
        controller = self._extension.controller
        self.assertIn("(stage_changes in the settings file)", controller.status)

        turn = _require(controller.submit("Make a box"), "turn task")
        await asyncio.wait_for(turn, timeout=30)  # it would time out with a question open

        self.assertFalse(_prim_exists(_BOX))
        self.assertEqual(_undo_steps(), 0)
        results = _results_for(provider.requests[1], call)
        self.assertEqual([result.content for result in results], [SETTING_DENIED_TEXT])
        await self._connect(ScriptedProvider([]))  # the next test starts with the usual settings

    async def test_a_settings_file_that_changes_is_felt_at_the_next_message(self) -> None:
        """``stage_changes`` goes from ``ask`` to ``deny-all`` in the file, without a new connection."""
        call = ToolCall("call-changed", "apply_scene_ops", _SCENE_OPS)
        provider = ScriptedProvider([_tool_round(call), _text_round("Your settings refuse it.")])
        url = "http://127.0.0.1:9/v1"  # never contacted, as in ``_settings``
        file: dict[str, object] = {
            "schema_version": 2,
            "active_profile": "Scripted",
            "profiles": [{"name": "Scripted", "base_url": url, "default_model": "scripted-model"}],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps({**file, "stage_changes": "ask"}), encoding="utf-8")
            await self._extension.connect(
                DefaultServiceFactory(path, provider_factory=lambda _config: provider)
            )
            controller = self._extension.controller
            self.assertTrue(controller.connected, controller.status)
            self.assertNotIn("stage_changes", controller.status)

            path.write_text(json.dumps({**file, "stage_changes": "deny-all"}), encoding="utf-8")
            turn = _require(controller.submit("Make a box"), "turn task")
            await asyncio.wait_for(turn, timeout=30)  # it would time out with a prompt open

            self.assertIn("(stage_changes in the settings file)", controller.status)
            self.assertFalse(_prim_exists(_BOX))
            results = _results_for(provider.requests[1], call)
            self.assertEqual([result.content for result in results], [SETTING_DENIED_TEXT])
            self.assertFalse(provider.closed)
            await self._connect(ScriptedProvider([]))  # the next test starts with the usual settings

    async def test_with_python_off_run_python_is_not_offered_and_cannot_run(self) -> None:
        """No tool, no mention in the system prompt; a call anyway runs nothing and asks nobody."""
        self.assertTrue(default_settings().allow_python)  # so it is off only where the settings say so
        call = ToolCall("call-python-off", "run_python", _PYTHON)
        provider = ScriptedProvider([_tool_round(call), _text_round("Python is turned off.")])
        await self._connect(provider)

        turn = _require(self._extension.controller.submit("Add a ball with Python"), "turn task")
        await asyncio.wait_for(turn, timeout=30)  # it would time out with a question open

        self.assertNotIn("run_python", {spec.name for spec in provider.requests[0].tools})
        prompt = provider.requests[0].messages[0].content
        self.assertNotIn("run_python", prompt)
        self.assertIn("how to turn Python on", prompt)
        self.assertIn("Let the AI run Python", prompt)  # and how: with the gear of the window
        results = _results_for(provider.requests[1], call)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].is_error)
        self.assertIn("unknown tool", results[0].content)
        self.assertFalse(_prim_exists(_BALL))
        self.assertEqual(_undo_steps(), 0)

    async def _open_another_stage_while_it_asks(self, call: ToolCall, effect: ToolEffect) -> None:
        """The question waits, the user ticks "remember" and opens a new stage. The question goes away."""
        provider = ScriptedProvider([_tool_round(call), _text_round("Another stage is open.")])
        await self._connect(provider, python=True)
        approval, window = self._extension.approval, self._extension.window
        turn = _require(self._extension.controller.submit("Add it"), "turn task")
        self.assertTrue(await _wait_until(lambda: approval.pending is not None), "no question")
        self.assertEqual(_require(approval.pending, "request").effect, effect)
        await wait_until_ready(window)
        if effect is _WRITE:
            await ui_test.find(_REMEMBER).click()
        else:
            self.assertIsNone(ui_test.find(_REMEMBER))

        await omni.usd.get_context().new_stage_async()  # Kit closes the first one
        omni.kit.undo.clear_stack()
        await asyncio.wait_for(turn, timeout=30)
        self.assertIsNone(ui_test.find(_APPROVE))
        approval.answer(_APPROVED, remember=True)  # nothing is pending
        await ui_test.human_delay()

        for path in (_BOX, _BALL):
            self.assertFalse(_prim_exists(path), path)
        self.assertEqual(_undo_steps(), 0)
        self.assertFalse(approval.remembers_writes)
        results = _results_for(provider.requests[1], call)
        self.assertEqual([(r.content, r.is_error) for r in results], [(STAGE_CHANGED_TEXT, True)])
        shown = ("tool_error", f"{call.name} failed: {STAGE_CHANGED_TEXT}")
        self.assertIn(shown, window.transcript())

    async def test_a_question_about_a_batch_goes_away_when_another_stage_is_opened(self) -> None:
        """apply_scene_ops: the stage that is open now stays as it was, and the window says why."""
        call = ToolCall("call-scene-switch", "apply_scene_ops", _SCENE_OPS)
        await self._open_another_stage_while_it_asks(call, _WRITE)

    async def test_a_question_about_python_goes_away_when_another_stage_is_opened(self) -> None:
        """run_python: the same, because its code would get the stage that is open now."""
        call = ToolCall("call-python-switch", "run_python", _PYTHON)
        await self._open_another_stage_while_it_asks(call, _EXTERNAL)

    async def test_the_box_and_the_button_of_the_card_approve_a_real_batch(self) -> None:
        """Both changes are on the card. One click makes them, and the box holds for the next batch."""
        call = ToolCall("call-card", "apply_scene_ops", _SCENE_OPS)
        again = ToolCall("call-card-2", "apply_scene_ops", _SCENE_OPS.replace(_BOX, _BALL))
        done = _text_round("Done.")
        await self._connect(ScriptedProvider([_tool_round(call), done, _tool_round(again), done]))
        turn = _require(self._extension.controller.submit("Make a box"), "turn task")
        await wait_until_ready(self._extension.window)
        changes = [cast(str, change.widget.text) for change in ui_test.find_all(_SUMMARY)]
        self.assertEqual(changes, [f"Create {_BOX} (Cube)", f"Set {_BOX}: translate to (1, 2, 3)"])
        self.assertFalse(_prim_exists(_BOX))
        await ui_test.find(_REMEMBER).click()
        await ui_test.find(_APPROVE).click()
        await asyncio.wait_for(turn, timeout=30)
        self.assertTrue(_prim_exists(_BOX))
        self.assertTrue(self._extension.approval.remembers_writes)
        turn = _require(self._extension.controller.submit("And a ball"), "turn task")
        await asyncio.wait_for(turn, timeout=30)  # it would time out with a question open
        self.assertTrue(_prim_exists(_BALL))

    async def test_the_card_says_what_the_value_was_before(self) -> None:
        """The value of now is in the line of the change, and reading it changes nothing.

        The second question of the turn comes up in the place of the first, and says so.
        """
        place = (0.0, 75.0, 0.0)
        KitSceneGateway().apply([CreatePrim(_BOX, "Cube"), SetTransform(_BOX, translate=place)])
        steps = _undo_steps()
        up, down = (
            ToolCall(
                f"call-to-{height}",
                "apply_scene_ops",
                json.dumps({"ops": [{"action": "set_transform", "path": _BOX, "translate": [0, height, 0]}]}),
            )
            for height in (85, 75)
        )
        rounds = [_tool_round(up), _tool_round(down), _text_round("Moved.")]
        await self._connect(ScriptedProvider(rounds))
        approval = self._extension.approval
        turn = _require(self._extension.controller.submit("Raise the box, and lower it"), "turn task")
        for call, change in ((up, "(0, 75, 0) -> (0, 85, 0)"), (down, "(0, 85, 0) -> (0, 75, 0)")):
            asked = await _wait_until(
                lambda call=call: approval.pending is not None and approval.pending.call_id == call.id
            )
            self.assertTrue(asked, f"no question about {call.id}")
            await wait_until_ready(self._extension.window)
            changes = [cast(str, change.widget.text) for change in ui_test.find_all(_SUMMARY)]
            self.assertEqual(changes, [f"Set {_BOX}: translate {change}"])
            before = [cast(str, label.widget.text) for label in ui_test.find_all(_BEFORE)]
            another = "Another question. You approved the one before."
            self.assertEqual(before, [another] if call is down else [])
            self.assertEqual(_undo_steps(), steps)
            steps += 1
            await ui_test.find(_APPROVE).click()
        await asyncio.wait_for(turn, timeout=30)
        self.assertEqual(_undo_steps(), steps)

    async def test_a_turn_goes_on_in_the_stage_that_its_python_opened(self) -> None:
        """The code makes a stage and the next edit lands in it, but asks in spite of the opt-in."""
        edit = ToolCall("call-edit", "apply_scene_ops", _SCENE_OPS)
        code = '{"code": "omni.usd.get_context().new_stage()"}'
        opening = ToolCall("call-new-stage", "run_python", code)
        done = _text_round("Done.")
        rounds = [_tool_round(edit), done, _tool_round(opening), _tool_round(edit), done]
        provider = ScriptedProvider(rounds)
        await self._connect(provider, python=True)
        approval = self._extension.approval
        turn = _require(self._extension.controller.submit("Make a box"), "turn task")
        self.assertTrue(await _wait_until(lambda: approval.pending is not None), "no question")
        approval.answer(_APPROVED, remember=True)
        await asyncio.wait_for(turn, timeout=30)
        self.assertTrue(approval.remembers_writes)
        first = KitSceneGateway().stage_key()

        turn = _require(self._extension.controller.submit("Make a new stage with a box"), "turn task")
        for call in (opening, edit):
            asked = await _wait_until(
                lambda name=call.name: approval.pending is not None and approval.pending.tool_name == name
            )
            self.assertTrue(asked, f"no question about {call.name}")
            self.assertEqual(_prim_exists(_BOX), call is opening)  # the new stage is empty
            approval.answer(_APPROVED)
        await asyncio.wait_for(turn, timeout=30)

        self.assertNotIn(KitSceneGateway().stage_key(), (None, first))
        self.assertTrue(_prim_exists(_BOX))
        self.assertFalse(approval.remembers_writes)
        self.assertFalse(_results_for(provider.requests[-1], edit)[-1].is_error)

    async def test_the_session_approval_covers_neither_another_stage_nor_a_host_path(self) -> None:
        """With the opt-in, an edit runs, a URL asks, and so does any edit on a stage opened later."""
        call = ToolCall("call-session", "apply_scene_ops", _SCENE_OPS)
        url = (
            f'{{"ops": [{{"action": "set_attribute", "path": "{_BOX}", '
            '"name": "inputs:file", "value": "https://host.invalid/a.png"}]}'
        )
        texture = ToolCall("call-url", "apply_scene_ops", url)
        done = _text_round("Done.")
        rounds = [_tool_round(call), done, _tool_round(texture), done, _tool_round(call), done]
        await self._connect(ScriptedProvider(rounds))
        approval = self._extension.approval
        turn = _require(self._extension.controller.submit("Make a box"), "turn task")
        self.assertTrue(await _wait_until(lambda: approval.pending is not None), "no question")
        approval.answer(_APPROVED, remember=True)
        await asyncio.wait_for(turn, timeout=30)
        self.assertTrue(_prim_exists(_BOX))
        self.assertTrue(approval.remembers_writes)

        await self._run_turn("Use this texture", _DENIED, _WRITE, texture.name)
        self.assertTrue(approval.remembers_writes)

        await omni.usd.get_context().new_stage_async()
        self.assertFalse(approval.remembers_writes)
        await self._run_turn("Make a box here", _DENIED, _WRITE, call.name)
        self.assertFalse(_prim_exists(_BOX))

    async def test_run_python_needs_approval_and_is_one_undo_step(self) -> None:
        """run_python is EXTERNAL: it waits for approval, runs once, and one undo reverts both commands."""
        call = ToolCall("call-python", "run_python", _PYTHON)
        provider = ScriptedProvider([_tool_round(call), _text_round("Ran it.")])
        await self._connect(provider, python=True)

        await self._run_turn("Add a ball with Python", _APPROVED, _EXTERNAL, call.name)

        self.assertIn("run_python", {spec.name for spec in provider.requests[0].tools})
        self.assertTrue(_prim_exists(_BALL))
        results = _results_for(provider.requests[1], call)
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].is_error, results[0].content)
        self.assertFalse(results[0].trusted)
        self.assertIn("created True moved (4.0, 5.0, 6.0)", results[0].content)

        # Two commands ran, but they are one top-level undo entry.
        self.assertEqual(_undo_steps(), 1)
        omni.kit.undo.undo()
        # No prim and no leftover "over" from the move: both commands were reverted.
        self.assertFalse(_prim_exists(_BALL))
        self.assertEqual(_undo_steps(), 0)

    async def test_denied_run_python_runs_nothing(self) -> None:
        """A DENIED run_python call leaves the stage and the undo stack unchanged."""
        call = ToolCall("call-python-denied", "run_python", _PYTHON)
        provider = ScriptedProvider([_tool_round(call), _text_round("Not run.")])
        await self._connect(provider, python=True)

        await self._run_turn("Add a ball with Python", _DENIED, _EXTERNAL, call.name)

        self.assertFalse(_prim_exists(_BALL))
        self.assertEqual(_undo_steps(), 0)
