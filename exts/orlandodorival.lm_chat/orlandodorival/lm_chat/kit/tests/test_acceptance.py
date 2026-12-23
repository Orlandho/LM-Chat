# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""End-to-end acceptance test of the real agent graph inside Kit.

The extension's ``DefaultServiceFactory`` builds the graph exactly as at startup
(``app.compose.build_services``: real ``ToolCallingAgentLoop``, real
``KitSceneGateway``, real ``KitPythonExecutor``, the extension's ``KitApprovalGate``),
with one stand-in: the provider, which replays scripted rounds and never opens a
network connection. The approval prompt is answered programmatically. ``run_python`` is
off by default, so its tests turn on ``allow_python_in_kit``.

Flow under test: user message -> the provider asks for ``apply_scene_ops`` (create a
prim, set its transform) -> the WRITE approval gate -> the Kit scene gateway applies
the batch -> the tool result goes back to the provider -> final text.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from typing import TypeVar, cast

import omni.kit.app
import omni.kit.test
import omni.kit.undo
import omni.usd

from ...agent.approval import ApprovalDecision
from ...agent.tool_calling_loop import DENIED_TEXT, ToolCallingAgentLoop
from ...app.settings import AppSettings, ProviderProfile
from ...domain.events import Done, FinishReason, StreamEvent, TextDelta, ToolCallDelta
from ...domain.messages import Message, Role, ToolCall, ToolResult
from ...domain.tools import ToolEffect
from ...providers.base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig, ProviderKind
from ..extension import DefaultServiceFactory, LMChatExtension, get_extension
from ..scene_gateway import KitSceneGateway

_T = TypeVar("_T")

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
    settings = AppSettings((profile,), "Scripted")
    return replace(settings, allow_python_in_kit=True) if python else settings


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
        """Leave no prompt or turn behind."""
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
        services = _require(self._extension.services, "connected services")
        self.assertIsInstance(services.loop, ToolCallingAgentLoop)

    async def _run_turn(self, text: str, decision: ApprovalDecision, effect: ToolEffect, tool: str) -> None:
        turn = _require(self._extension.controller.submit(text), "turn task")
        approval = self._extension.approval
        self.assertTrue(await _wait_until(lambda: approval.pending is not None), "no approval prompt")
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

    async def test_by_default_run_python_is_not_offered_and_cannot_run(self) -> None:
        """No tool, no mention in the system prompt; a call anyway runs nothing and asks nobody."""
        call = ToolCall("call-python-off", "run_python", _PYTHON)
        provider = ScriptedProvider([_tool_round(call), _text_round("Python is turned off.")])
        await self._connect(provider)

        turn = _require(self._extension.controller.submit("Add a ball with Python"), "turn task")
        await asyncio.wait_for(turn, timeout=30)  # it would time out with a prompt open

        self.assertNotIn("run_python", {spec.name for spec in provider.requests[0].tools})
        prompt = provider.requests[0].messages[0].content
        self.assertNotIn("run_python", prompt)
        self.assertIn("allow_python_in_kit", prompt)
        results = _results_for(provider.requests[1], call)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].is_error)
        self.assertIn("unknown tool", results[0].content)
        self.assertFalse(_prim_exists(_BALL))
        self.assertEqual(_undo_steps(), 0)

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
