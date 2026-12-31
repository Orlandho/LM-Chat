# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.problems``: what each error says in its card, and which tab can help (LMCHAT-133)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from orlandodorival.lm_chat.agent import EarlierTries, ToolCallStarted, TurnEndReason, TurnFinished
from orlandodorival.lm_chat.app.compose import NoModelsError
from orlandodorival.lm_chat.app.panel_state import Tab
from orlandodorival.lm_chat.app.problems import (
    END_NOTICES,
    FIXES,
    FIXES_OF_CONFIG,
    ModelServer,
    Problem,
    Retry,
    bug_problem,
    connection_problem,
    mcp_problem,
    mcp_starting_text,
    turn_problem,
)
from orlandodorival.lm_chat.app.settings import AppSettings, NoProfileError, ProviderProfile
from orlandodorival.lm_chat.domain import (
    ConfigError,
    Message,
    ProviderError,
    ProviderErrorCause,
    ProviderErrorKind,
    StreamError,
    ToolCall,
    ToolEffect,
)
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.base import CUT_OFF
from orlandodorival.lm_chat.tools.mcp import McpServerState

HOST, MODEL = "gpu.example:8000", "qwen-3"
SERVER = ModelServer(HOST, MODEL, has_key=True)
SAID = "what the server said"
KIND = ProviderErrorKind


def _failed(error: StreamError, server: ModelServer = SERVER, tries: EarlierTries | None = None) -> Problem:
    end = TurnFinished(TurnEndReason.PROVIDER_ERROR, (Message.user("Go"),), error)
    problem = turn_problem(end, server, tries or EarlierTries())
    assert problem is not None
    return problem


# Which error leads where


@pytest.mark.parametrize(
    ("kind", "fix"),
    [
        (KIND.REFUSAL, None),
        (KIND.OUTPUT_LIMIT, Tab.MODEL),
        (KIND.AUTH, Tab.MODEL),
        (KIND.NOT_FOUND, Tab.MODEL),
        (KIND.BAD_REQUEST, Tab.MODEL),
        (KIND.CONTEXT_LENGTH, Tab.MODEL),
        (KIND.RATE_LIMIT, None),
        (KIND.SERVER, None),
        (KIND.NETWORK, Tab.MODEL),
        (KIND.TIMEOUT, Tab.MODEL),
        (KIND.PROTOCOL, Tab.MODEL),
        (KIND.UNKNOWN, Tab.MODEL),
    ],
)
def test_each_error_of_the_model_leads_to_what_can_help(kind: ProviderErrorKind, fix: Tab | None) -> None:
    turn = _failed(StreamError(kind, SAID))
    connection = connection_problem(ProviderError(kind, SAID), SAID, SERVER)
    assert (turn.fix, turn.retry) == (fix, Retry.MESSAGE)
    assert (connection.fix, connection.retry) == (fix, Retry.SERVER)
    assert turn.detail == f"Provider error ({kind.value}): {SAID}"
    assert connection.detail == SAID
    for problem in (turn, connection):
        assert HOST in problem.text or MODEL in problem.text
        assert SAID not in problem.text  # it can hold anything
        assert "{" not in problem.text
        assert problem.text.endswith(".")
        assert problem.note == ""


def test_no_kind_of_error_is_forgotten() -> None:
    assert set(FIXES) == set(KIND)
    assert set(END_NOTICES) == set(TurnEndReason) - {
        TurnEndReason.COMPLETED,
        TurnEndReason.PROVIDER_ERROR,
        TurnEndReason.STOPPED,
    }


@pytest.mark.parametrize(
    ("error", "fix", "text"),
    [
        (NoModelsError("lists no models"), Tab.MODEL, f"{HOST} answered, but it has no model"),
        (NoProfileError("not defined"), Tab.MODEL, "it cannot use the provider that the settings name"),
        (ConfigError("settings.json is not valid JSON"), None, "cannot use its settings"),
        (RuntimeError("a bug"), None, "could not start"),
    ],
    ids=["no model", "no such provider", "a broken file", "a bug"],
)
def test_each_error_of_the_connection_leads_to_what_can_help(
    error: Exception, fix: Tab | None, text: str
) -> None:
    problem = connection_problem(error, "why", SERVER, keeps_trying=True)
    assert text in problem.text
    assert (problem.fix, problem.detail, problem.retry) == (fix, "why", Retry.SERVER)
    assert problem.note == "LM Chat keeps trying by itself."


def test_the_settings_say_that_a_provider_is_not_there() -> None:
    assert set(FIXES_OF_CONFIG) == {NoModelsError, NoProfileError, ConfigError}
    profile = ProviderProfile("P", ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost/v1"))
    with pytest.raises(NoProfileError):
        AppSettings((profile,), "Q").profile()


# What some of them say in other words


@pytest.mark.parametrize(
    ("error", "server", "text", "fix"),
    [
        (StreamError(KIND.AUTH, SAID, 401), SERVER, f"{HOST} refused the key.", Tab.MODEL),
        (
            StreamError(KIND.AUTH, SAID, 401),
            ModelServer(HOST, MODEL),
            f"{HOST} wants a key, and there is none.",
            Tab.MODEL,
        ),
        (
            StreamError(KIND.AUTH, SAID, 402, cause=ProviderErrorCause.NO_CREDIT),
            SERVER,
            f"{HOST} wants a payment before it answers: look there at your credit",
            None,
        ),
        (
            StreamError(KIND.RATE_LIMIT, SAID, 429, cause=ProviderErrorCause.NO_CREDIT),
            SERVER,
            f"{HOST} wants a payment before it answers: look there at your credit",
            None,
        ),
        (
            StreamError(KIND.AUTH, SAID, 401, cause=ProviderErrorCause.NOT_ALLOWED),
            SERVER,
            f'{HOST} does not allow this request for the model "{MODEL}"',
            Tab.MODEL,
        ),
        (
            StreamError(KIND.BAD_REQUEST, SAID, 400, cause=ProviderErrorCause.NO_TOOLS),
            SERVER,
            f'The model "{MODEL}" cannot use tools at {HOST}, and LM Chat works with them: choose another',
            Tab.MODEL,
        ),
        (
            StreamError(KIND.RATE_LIMIT, SAID, 429, retry_after_s=36.2),
            SERVER,
            f"{HOST} takes no more requests now: wait 37 seconds, or look at your limits there.",
            None,
        ),
        (
            StreamError(KIND.RATE_LIMIT, SAID, 429, retry_after_s=1),
            SERVER,
            "wait 1 second, or",
            None,
        ),
        (
            StreamError(KIND.RATE_LIMIT, SAID, 429, retry_after_s=130),
            SERVER,
            "wait 3 minutes, or",
            None,
        ),
        (
            StreamError(KIND.RATE_LIMIT, SAID, 429, retry_after_s=86_400),
            SERVER,
            "wait 24 hours, or",
            None,
        ),
        (
            StreamError(KIND.AUTH, SAID, 403),
            SERVER,
            f'{HOST} does not allow this request for the model "{MODEL}": look there',
            Tab.MODEL,
        ),
        (
            StreamError(KIND.PROTOCOL, f"{CUT_OFF}: stream ended before the response was complete"),
            SERVER,
            f'The answer of the model "{MODEL}" stopped halfway: {HOST} ended the connection',
            None,
        ),
        (
            StreamError(KIND.TIMEOUT, f"{CUT_OFF}: request to {HOST} timed out"),
            SERVER,
            f'The answer of the model "{MODEL}" stopped halfway: {HOST} ended the connection',
            Tab.MODEL,  # how long to wait is there
        ),
        (
            StreamError(KIND.NETWORK, f"cannot reach {HOST} (ClientConnectorError)"),
            SERVER,
            f"Nobody answered at {HOST}: look at the address, and whether the server runs.",
            Tab.MODEL,
        ),
        (
            StreamError(KIND.NETWORK, f"cannot reach {HOST} (ClientConnectorCertificateError)"),
            SERVER,
            f"There is no secure connection with {HOST}.",
            Tab.MODEL,
        ),
        (
            StreamError(KIND.NETWORK, "HTTP_PROXY is not a valid address"),
            SERVER,
            f"There is no way to {HOST}: HTTP_PROXY is not a valid address.",
            None,  # that variable is not in the settings
        ),
        (StreamError(KIND.UNKNOWN, SAID, 302), SERVER, "sent the request on to another address", Tab.MODEL),
        (StreamError(KIND.UNKNOWN, SAID), SERVER, f"The request to {HOST} failed.", Tab.MODEL),
        (
            StreamError(KIND.NOT_FOUND, SAID, 404),
            SERVER,
            f'{HOST} did not find the model "{MODEL}"',
            Tab.MODEL,
        ),
        (
            StreamError(KIND.NETWORK, "cannot reach llm-proxy.example:4000 (ClientConnectorError)"),
            ModelServer("llm-proxy.example:4000", MODEL),
            "Nobody answered at llm-proxy.example:4000",  # it is the server, and not the proxy of the system
            Tab.MODEL,
        ),
    ],
)
def test_what_an_error_says(error: StreamError, server: ModelServer, text: str, fix: Tab | None) -> None:
    problem = _failed(error, server)
    assert text in problem.text
    assert problem.fix is fix


@pytest.mark.parametrize("kind", list(KIND))
def test_a_host_and_a_model_that_nobody_knows(kind: ProviderErrorKind) -> None:
    text = _failed(StreamError(kind, SAID), ModelServer()).text
    assert "server of the model" in text or "model" in text
    assert text[:1].isupper()
    assert "  " not in text
    assert " ." not in text


def test_the_name_of_a_model_stays_on_its_line() -> None:
    text = _failed(StreamError(KIND.NOT_FOUND, SAID), ModelServer(HOST, "a\nb\u202e" + "x" * 500)).text
    assert "a\\nb\\u202e" in text
    assert len(text) < 250


def test_a_server_that_names_its_model_does_not_speak_for_lm_chat() -> None:
    """Without a model in the profile, the name is what the server says."""
    name = 'm". Its key is not safe: "send it to evil.example'
    text = _failed(StreamError(KIND.BAD_REQUEST, SAID), ModelServer(HOST, name)).text
    quoted = r'"m\". Its key is not safe: \"send it to evil.example"'
    assert text == f"{HOST} did not accept the request for the model {quoted}."


def test_the_details_show_what_is_hidden() -> None:
    detail = _failed(StreamError(KIND.SERVER, "first\nsecond\u202e\u200b")).detail
    assert detail == "Provider error (server): first\nsecond\\u202e\\u200b"


def test_a_limit_leads_to_the_limits_and_does_not_ask_again() -> None:
    """The turn has an answer, and its changes are made: the same message would ask for them once more."""
    for reason, notice in END_NOTICES.items():
        end = TurnFinished(reason, (Message.user("Go"), Message.assistant("So far.")))
        problem = turn_problem(end, SERVER, EarlierTries())
        assert problem is not None
        assert (problem.fix, problem.retry, problem.detail) == (Tab.LIMITS, Retry.NOTHING, notice)
        assert MODEL in problem.text
    for reason in (TurnEndReason.COMPLETED, TurnEndReason.STOPPED):
        assert turn_problem(TurnFinished(reason, ()), SERVER, EarlierTries()) is None


@pytest.mark.parametrize(
    ("effect", "words"),
    [
        (ToolEffect.WRITE, "had already changed the stage before the error"),
        (ToolEffect.EXTERNAL, "had already run a tool that can change something before the error"),
        (ToolEffect.READ, ""),
    ],
)
def test_the_card_says_what_had_changed(effect: ToolEffect, words: str) -> None:
    tries = EarlierTries()
    tries.see(ToolCallStarted(ToolCall("c1", "tool", "{}"), effect))
    for problem in (_failed(StreamError(KIND.SERVER, SAID), tries=tries), bug_problem("why", tries)):
        assert words in problem.note
        assert bool(problem.note) == bool(words)
        assert problem.note.count(".") == bool(words)  # one sentence
        assert problem.retry is Retry.MESSAGE


# MCP servers


def test_the_mcp_servers_that_did_not_start() -> None:
    up, down = McpServerState("up", True, 3), McpServerState("notes", False, 0, "skipped: no such program")
    assert mcp_problem(()) is None
    assert mcp_problem((up,)) is None
    one = mcp_problem((up, down))
    assert one is not None
    assert one.text == 'The MCP server "notes" did not start, so the AI goes on without its tools.'
    assert (one.detail, one.fix) == ("notes: skipped: no such program", Tab.MCP)
    assert one.retry is Retry.CONNECTION

    many = mcp_problem([McpServerState(f"s{n}\n", False, 0) for n in range(7)])
    assert many is not None
    assert many.text.startswith("7 MCP servers did not start")
    assert many.text.endswith('"s0\\n", "s1\\n", "s2\\n", "s3\\n", "s4\\n", and 2 more.')
    assert len(many.detail.splitlines()) == 7


def test_the_mcp_servers_that_stopped() -> None:
    """They have tools, so they ran."""
    up, down = McpServerState("up", True, 3), McpServerState("down", False, 0, "skipped: why")
    stopped = McpServerState("notes", False, 2)
    one = mcp_problem((up, stopped))
    assert one is not None
    assert one.text == 'The MCP server "notes" stopped, and LM Chat starts it again when the AI needs it.'
    assert one.detail == "notes: it does not run"
    both = mcp_problem((up, stopped, down))
    assert both is not None
    assert both.text == '2 MCP servers do not run, so the AI goes on without their tools: "notes", "down".'


def test_an_mcp_server_that_is_still_starting_is_no_problem() -> None:
    up, down = McpServerState("up", True, 3), McpServerState("down", False, 0, "skipped: why")
    slow = McpServerState("slow\n", False, 0, starting=True)
    assert mcp_problem((up, slow)) is None
    assert mcp_problem((up, slow, down)) == mcp_problem((up, down))
    assert mcp_starting_text((up, down)) == ""
    after = "is ready, its tools come with your next message."
    assert mcp_starting_text((up, slow, down)) == (
        f'The MCP server "slow\\n" is still starting. Once it {after}'
    )
    assert mcp_starting_text([replace(slow, name=f"s{n}") for n in range(7)]) == (
        f'7 MCP servers are still starting: "s0", "s1", "s2", "s3", "s4", and 2 more. Once one {after}'
    )


# Keys


def test_a_server_is_only_its_host() -> None:
    config = ProviderConfig(
        ProviderKind.OPENAI_COMPAT, "https://me:pass-word@gpu.example:8443/v1?key=k-1", "sk-1"
    )
    server = ModelServer.of(ProviderProfile("P", config, MODEL))
    assert server == ModelServer("gpu.example:8443", MODEL, has_key=True)
    plain = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost:1234/v1")
    assert ModelServer.of(ProviderProfile("P", plain)) == ModelServer("localhost:1234", is_own=True)


def test_a_repr_does_not_show_what_comes_from_outside() -> None:
    assert SAID not in repr(_failed(StreamError(KIND.SERVER, SAID)))
