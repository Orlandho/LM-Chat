# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The server of the model answers, and does not have the model: LM Chat is not ready (LMCHAT-167).

A user deleted the model of the settings from LM Studio, and 2.2.0 said "Ready" until a message failed. With
the server off, it said it for as long as nobody wrote. The controller, the connection and the agent graph are
the real ones here, and the waits are simulated.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from itertools import pairwise

import pytest

from orlandodorival.lm_chat.app.chat import SLOW, THINKING
from orlandodorival.lm_chat.app.compose import choose_model
from orlandodorival.lm_chat.app.connection import WATCH_WAIT_S, Connection
from orlandodorival.lm_chat.app.panel_state import Tab
from orlandodorival.lm_chat.app.problems import Retry
from orlandodorival.lm_chat.app.slow_answer import SlowAnswers
from orlandodorival.lm_chat.app.status import (
    Doubt,
    ModelMissingError,
    ModelState,
    NoModelsError,
    StatusProbe,
    why_not_listed,
)
from orlandodorival.lm_chat.domain import (
    Message,
    ProviderError,
    ProviderErrorKind,
    StreamError,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
)
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.base import CUT_OFF, ModelInfo, is_own_server
from orlandodorival.lm_chat.providers.openai_compat import OpenAICompatProvider

from ..agent.fakes import FakeProvider, text_round
from ..providers.fake_server import FakeServer, Script
from .test_chat import RecordingView
from .test_connection import DOWN, TIMEOUT_S, Host, Model
from .test_ready import KEEPS_TRYING, LOST, Named, _card, _connect, _state  # pyright: ignore[reportPrivateUsage]

READY = "Ready. P: m-1"
OFF = ProviderError(ProviderErrorKind.NETWORK, DOWN, retryable=True)
GONE = 'Not ready: localhost:1234 does not have the model "m-1". LM Chat keeps trying.'
EMPTY = "Not ready: localhost:1234 answered, but it has no model. LM Chat keeps trying."


def studio(*names: str) -> tuple[ModelInfo, ...]:
    return tuple(ModelInfo(name, in_lm_studio=True) for name in names)


def ollama(*names: str) -> tuple[ModelInfo, ...]:
    return tuple(ModelInfo(name, in_ollama=True) for name in names)


def others(*names: str) -> tuple[ModelInfo, ...]:
    return tuple(map(ModelInfo, names))


async def _spin() -> None:
    """Let every task do what it can without waiting."""
    for _ in range(30):
        await asyncio.sleep(0)


# What the list says


@pytest.mark.parametrize(
    ("models", "model"),
    [
        (others("m-1"), "m-1"),
        (others("M-1"), "m-1"),
        (ollama("qwen3:latest"), "qwen3"),
        (studio("qwen/qwen3.8-27b"), "qwen3.8-27b"),
        (studio("qwen3.8-27b"), "qwen/qwen3.8-27b"),
        (studio("qwen/qwen3.8-27b@q4_k_m"), "qwen/qwen3.8-27b"),
        (studio("qwen/qwen3.8-27b:2"), "qwen/qwen3.8-27b"),
    ],
)
def test_a_model_is_listed_by_any_name_that_its_server_takes(
    models: tuple[ModelInfo, ...], model: str
) -> None:
    assert why_not_listed(models, model, own_server=True) is None


@pytest.mark.parametrize("own_server", [True, False])
@pytest.mark.parametrize(
    ("models", "model"),
    [
        (studio("google/gemma-3-12b"), "qwen/qwen3.8-27b"),
        (studio("qwen/qwen3.8-9b"), "qwen/qwen3.8-27b"),
        (ollama("qwen3:8b"), "qwen3"),
        (ollama("qwen3:8b"), "qwen3:4b"),
    ],
)
def test_in_lm_studio_and_ollama_a_name_that_is_missing_is_a_model_that_is_missing(
    models: tuple[ModelInfo, ...], model: str, own_server: bool
) -> None:
    found = why_not_listed(models, model, own_server=own_server)
    assert isinstance(found, ModelMissingError)
    assert model in str(found)


@pytest.mark.parametrize(
    ("models", "model"),
    [
        (others("gpt-5"), "gpt-5-latest"),
        (others("org/model:2"), "org/model"),  # not LM Studio: that can be another model
        (ollama("qwen3:8b"), "deepseek-v4:671b-cloud"),
    ],
)
def test_elsewhere_a_name_that_is_missing_may_work(models: tuple[ModelInfo, ...], model: str) -> None:
    assert why_not_listed(models, model, own_server=True) is Doubt.NOT_LISTED


def test_an_empty_list_means_what_it_says_only_on_a_server_of_the_user() -> None:
    assert isinstance(why_not_listed((), "m-1", own_server=True), NoModelsError)
    assert why_not_listed((), "m-1", own_server=False) is Doubt.NOT_LISTED


@pytest.mark.parametrize(
    ("url", "own"),
    [
        ("http://localhost:1234/v1", True),
        ("http://127.0.0.1:1234/v1", True),
        ("http://[::1]:1234/v1", True),
        ("http://192.168.1.20:11434/v1", True),
        ("http://10.0.0.5/v1", True),
        ("http://workstation:8000/v1", True),
        ("http://nas.local:8000/v1", True),
        ("http://gpu.home.arpa/v1", True),
        ("https://api.openai.com/v1", False),
        ("https://openrouter.ai/api/v1", False),
        ("http://8.8.8.8/v1", False),
        ("https://localhost.example.com/v1", False),
        ("not a url", False),
        ("http://[broken/v1", False),
    ],
)
def test_which_servers_are_those_of_the_user(url: str, own: bool) -> None:
    assert is_own_server(url) is own


async def test_who_owns_a_model_says_which_program_serves_it() -> None:
    server = FakeServer()
    await server.start()
    body = '{"data": [{"id": "a", "owned_by": "library"}, {"id": "b", "owned_by": "organization_owner"}]}'
    server.script("GET", "/v1/models", Script(body=body))
    provider = OpenAICompatProvider(ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url))
    try:
        models = await provider.list_models()
    finally:
        await provider.aclose()
        await server.stop()
    assert [(model.id, model.in_ollama, model.in_lm_studio) for model in models] == [
        ("a", True, False),
        ("b", False, True),
    ]


@pytest.mark.parametrize("name", ["text-embedding-nomic-embed-text-v1.5", "bge-reranker-v2-m3"])
async def test_a_model_that_cannot_chat_is_not_chosen(name: str) -> None:
    class Lists(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            return studio(name, "qwen/qwen3.8-27b")

    assert await choose_model(Lists(), Named(model="").profile) == "qwen/qwen3.8-27b"


async def test_with_only_models_that_cannot_chat_there_is_none() -> None:
    class Lists(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            return studio("text-embedding-nomic-embed-text-v1.5")

    with pytest.raises(NoModelsError):
        await choose_model(Lists(), Named(model="").profile)


# When LM Chat starts


async def test_a_deleted_model_is_not_ready_and_a_card_says_what_to_do() -> None:
    host, model = Host(stop_at=2), Model(text_round("Hello."))
    model.models = studio("another/model")
    await _connect(host, Named(model.client))
    assert host.controller.status == GONE
    assert await _state(host) is ModelState.NO_MODEL
    card = _card(host.view)
    assert card.text == (
        'localhost:1234 does not have the model "m-1": choose another one in the settings, or load it there.'
    )
    assert (card.fix, card.retry, card.note) == (
        Tab.MODEL,
        Retry.SERVER,
        "LM Chat keeps trying by itself.",
    )

    # The user loads it, and does nothing else.
    model.models = studio("m-1", "another/model")
    host.time.go_on.set()
    await asyncio.wait_for(host.view.ready.wait(), TIMEOUT_S)
    assert (host.controller.status, host.view.problems) == (READY, ())
    assert await _state(host) is ModelState.CONNECTED
    await host.close()


async def test_a_server_without_a_model_is_not_ready() -> None:
    host, model = Host(), Model()
    model.models = ()
    await _connect(host, Named(model.client))
    assert host.controller.status == EMPTY
    assert _card(host.view).text == "localhost:1234 answered, but it has no model: load one there first."
    await host.close()


async def test_a_message_goes_also_when_the_list_does_not_have_the_model() -> None:
    """LM Studio loads a model that was just downloaded, and its list can be a moment behind."""
    host, model = Host(), Model(text_round("Hello."))
    model.models = studio("another/model")
    await _connect(host, Named(model.client))
    await host.chat("Hi")
    assert host.controller.history[-1] == Message.assistant("Hello.")
    assert (host.controller.status, host.view.problems) == (READY, ())
    await host.close()


async def test_a_name_that_may_work_is_ready_with_a_word_about_it() -> None:
    host, model = Host(), Model(text_round("Hello."))
    model.models = others("another")
    await _connect(host, Named(model.client))
    doubt = 'localhost:1234 does not list the model "m-1", so look at its name if no answer comes.'
    assert (host.controller.status, host.view.problems) == (f"{READY}. {doubt}", ())
    assert await _state(host) is ModelState.UNKNOWN
    await host.chat("Hi")
    assert host.controller.status == READY  # it did work
    await host.close()


# When a turn fails


async def test_a_turn_that_fails_because_the_model_is_gone_says_so_at_once() -> None:
    """LM Studio answers 400 or 404 to a model that it no longer has. The list says why."""

    async def deleted() -> AsyncIterator[StreamEvent]:
        model.models = studio("another/model")
        yield StreamError(ProviderErrorKind.NOT_FOUND, "Invalid model identifier", 400)

    host, model = Host(), Model(text_round("One."), deleted)
    model.models = studio("m-1")
    await _connect(host, Named(model.client))
    await host.chat("One?")
    assert host.controller.status == READY
    await host.chat("Two?")
    await _spin()
    assert host.controller.status == GONE
    card = _card(host.view)  # one card, and not one for the turn and one for the server
    assert card.text.startswith('localhost:1234 does not have the model "m-1": choose another one')
    assert card.retry is Retry.MESSAGE
    await host.close()


@pytest.mark.parametrize("off", [False, True])
async def test_an_answer_that_stops_halfway_says_that(off: bool) -> None:
    """The server was there, so its address is right. The list says whether it still is."""

    async def half() -> AsyncIterator[StreamEvent]:
        model.error = OFF if off else None
        yield TextDelta("The robot has")
        yield StreamError(ProviderErrorKind.NETWORK, f"{CUT_OFF}: cannot reach it", retryable=True)

    host, model = Host(), Model(half)
    await _connect(host, Named(model.client))
    await host.chat("Hi")
    await _spin()
    stopped = 'The answer of the model "m-1" stopped halfway'
    assert host.controller.status == (KEEPS_TRYING if off else f"{stopped}.")
    card = _card(host.view)
    assert card.text.startswith("Nobody answered at localhost:1234" if off else stopped)
    assert card.retry is Retry.MESSAGE
    assert host.controller.new_chat()  # which has no such answer
    assert host.controller.status == (KEEPS_TRYING if off else READY)
    await host.close()


async def test_a_model_that_lm_chat_chose_and_is_gone_is_replaced_by_another_one() -> None:
    """The profile names none. "Try again" asked for the one that is gone, for ever."""

    async def deleted() -> AsyncIterator[StreamEvent]:
        model.models = studio("another/model")
        yield StreamError(ProviderErrorKind.NOT_FOUND, "Invalid model identifier", 400)

    host, model = Host(), Model(deleted, text_round("Hello."))
    model.models = studio("m-1")
    await _connect(host, Named(model.client, model=""))
    assert host.controller.status == READY
    await host.chat("Hi")
    await _spin()
    assert host.controller.status == "Ready. P: another/model"
    assert (model.clients, model.most_clients) == (1, 1)
    said = 'localhost:1234 does not have the model "m-1" any more. LM Chat chooses another one.'
    assert said in host.view.notices()
    host.controller.try_again(_card(host.view))
    task = host.controller.task
    assert task is not None
    await asyncio.wait_for(task, TIMEOUT_S)
    assert host.controller.history[-1] == Message.assistant("Hello.")
    assert [request.model for request in model.requests] == ["m-1", "another/model"]
    await host.close()


async def test_without_any_model_left_it_waits_for_one() -> None:
    async def deleted() -> AsyncIterator[StreamEvent]:
        model.models = ()
        yield StreamError(ProviderErrorKind.NOT_FOUND, "No models loaded", 400)

    host, model = Host(), Model(deleted)
    model.models = studio("m-1")
    await _connect(host, Named(model.client, model=""))
    await host.chat("Hi")
    await _spin()
    assert host.controller.status == EMPTY
    await host.close()


# While the model takes its time


async def test_a_model_that_takes_long_to_start_is_told_until_it_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LM Studio can load a model for two minutes with the first message."""
    loaded, told = asyncio.Event(), asyncio.Event()

    async def loads() -> AsyncIterator[StreamEvent]:
        await loaded.wait()
        yield ToolCallDelta(0, "c1", "tool", "")
        await asyncio.sleep(0.1)  # a long call of a tool comes: that is no silence
        for event in text_round("Hello."):
            yield event

    class View(RecordingView):
        def set_status(self, text: str) -> None:
            super().set_status(text)
            if text == SLOW:
                told.set()

    monkeypatch.setattr(SlowAnswers.__init__, "__kwdefaults__", {"wait_s": 0.05})
    host, model = Host(View()), Model(loads, text_round("Again."))
    await _connect(host, Named(model.client))
    turn = host.send("Hi")
    await asyncio.wait_for(told.wait(), TIMEOUT_S)
    loaded.set()
    await asyncio.wait_for(turn, TIMEOUT_S)
    await host.chat("And again")
    assert host.view.statuses[-6:] == [THINKING, SLOW, THINKING, READY, THINKING, READY]
    await host.close()


async def test_nothing_is_told_after_the_user_stops_a_slow_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    async def never() -> AsyncIterator[StreamEvent]:
        await asyncio.Event().wait()
        yield TextDelta("")

    monkeypatch.setattr(SlowAnswers.__init__, "__kwdefaults__", {"wait_s": 0.02})
    host, model = Host(), Model(never)
    await _connect(host, Named(model.client))
    turn = host.send("Hi")
    await _spin()
    host.controller.stop()
    await asyncio.wait([turn], timeout=TIMEOUT_S)
    await asyncio.sleep(0.05)
    assert host.controller.status == "Stopped."
    await host.close()


# While nothing happens


class Watched(Host):
    """A chat in a window. ``seen`` is whether the user can see it."""

    def __init__(self) -> None:
        super().__init__(stop_at=0)
        self.seen = True
        self.naps: list[tuple[float, asyncio.Event]] = []
        self.connection = Connection(self.controller, self.gate, sleep=self._sleep, is_seen=lambda: self.seen)

    async def _sleep(self, delay: float) -> None:
        nap = (delay, asyncio.Event())
        self.naps.append(nap)
        try:
            await nap[1].wait()
        finally:
            self.naps.remove(nap)

    async def after(self, delay: float) -> None:
        """Let everybody who sleeps for ``delay`` go on."""
        await _spin()
        ended = [event for wait, event in self.naps if wait == delay]
        assert ended, self.naps
        for event in ended:
            event.set()
        await _spin()


async def test_a_server_that_goes_off_while_nobody_writes_is_told() -> None:
    host, model = Watched(), Model(text_round("Hello."))
    await _connect(host, Named(model.client))
    assert host.controller.status == READY
    await host.after(WATCH_WAIT_S)
    assert host.controller.status == READY

    model.error = OFF
    await host.after(WATCH_WAIT_S)
    assert host.controller.status == READY  # a server that is busy can miss one question
    await host.after(2)
    assert host.controller.status == f"Not connected: {DOWN}. LM Chat keeps trying."
    assert _card(host.view).text.startswith("Nobody answered at localhost:1234")

    asked = model.asked
    await host.after(WATCH_WAIT_S)
    assert model.asked == asked  # the tries ask already

    model.error = None
    await host.after(2)
    assert (host.controller.status, host.view.problems) == (READY, ())
    await host.close()
    assert host.naps == []


async def test_a_model_that_is_deleted_while_nobody_writes_is_told() -> None:
    host, model = Watched(), Model()
    model.models = studio("m-1")
    await _connect(host, Named(model.client))
    model.models = studio("another/model")
    await host.after(WATCH_WAIT_S)
    await host.after(2)
    assert host.controller.status == GONE
    await host.close()


async def test_one_question_without_an_answer_says_nothing() -> None:
    host, model = Watched(), Model()
    await _connect(host, Named(model.client))
    model.error = OFF
    await host.after(WATCH_WAIT_S)
    model.error = None
    await host.after(2)
    assert host.controller.status == READY
    assert host.view.problems == ()
    await host.close()


async def test_nobody_is_asked_while_the_user_does_not_see_the_chat() -> None:
    """Nor a server of the internet while they do: only when they come back to it."""
    for url, while_seen in (("http://localhost:1234/v1", 1), ("https://api.example.com/v1", 0)):
        host, model = Watched(), Model()
        await _connect(host, Named(model.client, base_url=url, api_key="placeholder"))
        counts = [model.asked]
        for seen in (True, False, False, True):
            host.seen = seen
            await host.after(WATCH_WAIT_S)
            counts.append(model.asked)
        news = [after - before for before, after in pairwise(counts)]
        assert news == [while_seen, 0, 0, 1]
        await host.close()


async def test_nobody_is_asked_while_a_turn_runs() -> None:
    going, done = asyncio.Event(), asyncio.Event()

    async def slow() -> AsyncIterator[StreamEvent]:
        going.set()
        await done.wait()
        for event in text_round("Hello."):
            yield event

    host, model = Watched(), Model(slow)
    await _connect(host, Named(model.client))
    asked, turn = model.asked, host.send("Hi")
    await asyncio.wait_for(going.wait(), TIMEOUT_S)
    await host.after(WATCH_WAIT_S)
    assert model.asked == asked
    done.set()
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert host.controller.status == READY
    await host.close()


async def test_a_message_while_the_server_is_asked_wins() -> None:
    """Its answer is newer than what the question gets."""
    host, model = Watched(), Model(text_round("Hello."))
    await _connect(host, Named(model.client))
    model.hang()
    await host.after(WATCH_WAIT_S)
    model.error = None
    await host.chat("Hi")
    model.error = OFF
    model.answers.set()
    await _spin()
    assert (host.controller.status, host.view.problems) == (READY, ())
    await host.close()


async def test_the_model_that_lm_chat_chose_can_go_while_a_turn_runs() -> None:
    """To choose another one ends the connection, and with it a turn that may be going well."""
    going, done = asyncio.Event(), asyncio.Event()

    async def slow() -> AsyncIterator[StreamEvent]:
        going.set()
        await done.wait()
        for event in text_round("Hello."):
            yield event

    host, model = Watched(), Model([LOST], slow)
    model.models = studio("m-1")
    await _connect(host, Named(model.client, model=""))
    await host.chat("Hi")
    assert host.controller.status == KEEPS_TRYING
    turn = host.send("Hi")
    await asyncio.wait_for(going.wait(), TIMEOUT_S)
    model.models, asked = studio("another/model"), model.asked
    await host.after(2)
    assert model.asked == asked + 1
    done.set()
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert host.controller.history[-1] == Message.assistant("Hello.")
    assert (host.controller.status, host.view.problems) == (READY, ())
    assert model.clients == 1
    await host.close()


@pytest.mark.parametrize("models", [studio("another/model"), ()], ids=["another", "none"])
async def test_an_answer_counts_more_than_a_list_that_still_does_not_have_the_model(
    models: tuple[ModelInfo, ...],
) -> None:
    """LM Studio answers for the model that it has. "Not ready" came back 32 seconds after each answer."""
    gone = StreamError(ProviderErrorKind.NOT_FOUND, "No models loaded", 400)
    host, model = Watched(), Model(text_round("Hello."), text_round("Again."), [gone], text_round("Back."))
    model.models = models
    await _connect(host, Named(model.client))
    assert host.controller.status.startswith("Not ready: ")
    for text in ("Hi", "And again"):
        await host.chat(text)
        asked = model.asked
        await host.after(WATCH_WAIT_S)
        assert model.asked == asked + 1
        assert (host.controller.status, host.view.problems) == (READY, ())

    # A turn that fails: then the list can say why.
    await host.chat("Hi")
    await _spin()
    assert host.controller.status.startswith("Not ready: ")

    # The list has the model again, and then not any more: that is news.
    await host.chat("Hi")
    model.models = studio("m-1")
    await host.after(WATCH_WAIT_S)
    assert host.controller.status == READY
    model.models = models
    await host.after(WATCH_WAIT_S)
    await host.after(2)
    assert host.controller.status.startswith("Not ready: ")
    await host.close()


@pytest.mark.parametrize("is_lost", [True, False])
async def test_the_list_counts_again_after_the_server_was_away(is_lost: bool) -> None:
    """It can come back without the model. One look without an answer is no news of the list."""
    host, model = Watched(), Model(text_round("Hello."), [LOST])
    model.models = studio("another/model")
    await _connect(host, Named(model.client))
    await host.chat("Hi")
    if is_lost:
        await host.chat("Hi")
        assert host.controller.status == KEEPS_TRYING
    else:
        model.error = OFF
        await host.after(WATCH_WAIT_S)
        model.error = None
    await host.after(2)
    assert host.controller.status == (GONE if is_lost else READY)
    await host.close()


async def test_a_message_that_is_too_long_is_an_answer_of_the_model() -> None:
    too_long = StreamError(ProviderErrorKind.CONTEXT_LENGTH, "HTTP 400", 400)
    host, model = Watched(), Model([too_long], [too_long])
    model.models = studio("another/model")
    await _connect(host, Named(model.client))
    for _ in range(2):
        await host.chat("Hi")
        await _spin()
        assert host.controller.status == READY
        assert _card(host.view).text.startswith("This conversation is too long for the model")
    await host.close()


async def test_new_settings_believe_the_list_again() -> None:
    host, model = Watched(), Model(text_round("Hello."))
    model.models = studio("another/model")
    await _connect(host, Named(model.client))
    await host.chat("Hi")
    assert host.controller.status == READY
    await _connect(host, Named(model.client))
    assert host.controller.status == GONE
    await host.close()


async def test_a_bug_in_one_look_does_not_end_the_watch(caplog: pytest.LogCaptureFixture) -> None:
    host, model = Watched(), Model()
    await _connect(host, Named(model.client))
    del host.seen  # so the window raises AttributeError
    for _ in range(3):
        await host.after(WATCH_WAIT_S)
    assert [r.getMessage() for r in caplog.records if r.exc_info] == [
        "LM-Chat could not look at the connection. It looks again"
    ]
    host.seen, model.error = True, OFF
    await host.after(WATCH_WAIT_S)
    await host.after(2)
    assert host.controller.status == KEEPS_TRYING
    await host.close()


async def test_without_a_window_nobody_watches() -> None:
    host, model = Host(), Model()
    await _connect(host, Named(model.client))
    await _spin()
    assert (model.asked, host.time.waits) == (1, [])
    await host.close()


async def test_the_state_for_a_program_says_that_the_model_is_missing() -> None:
    class Lists(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            return studio("another/model")

    status = await StatusProbe(Lists(), "m-1", None).ask(turn_running=False, unsaved_changes=None)
    assert status.to_json()["connection"] == "no_model"
    assert status.why == 'the model "m-1" is not in the list of the server'
