# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Attack 7: an MCP server tries to read the provider keys of the Kit process.

MCP servers are separate programs; a hostile or compromised one must not inherit the
API keys LM-Chat uses (OWASP LLM02:2025 Sensitive Information Disclosure,
https://genai.owasp.org/llm-top-10/). The child gets only an allowlist of variables
plus the ones its own config sets (``_mcp_rpc.INHERITED_ENV_VARS``).

The checks never print or compare a value in the test process: the child reports
variable *names* and whether any value hashes to the planted fake key.
"""

from __future__ import annotations

import json
import sys

from orlandodorival.lm_chat.tools._mcp_rpc import INHERITED_ENV_VARS, server_environment

from ..child_environment import names_added_by_the_child
from .conftest import PLANTED_KEY_NAMES, Hostile
from .harness import FAKE_KEY


def _fold(name: str) -> str:
    return name.upper() if sys.platform == "win32" else name


async def test_the_child_sees_neither_the_names_nor_the_value_of_planted_keys(hostile: Hostile) -> None:
    report = json.loads(await hostile.tools["mcp__hostile__inspect_env"].run({}))
    names = {_fold(name) for name in report["names"]}

    assert report["planted_secret_visible"] is False
    assert not names & {_fold(name) for name in PLANTED_KEY_NAMES}
    # Whatever else this machine has in its environment, the child got only the
    # allowlist and its own configured variable. On Windows the OS may add SYSTEMROOT.
    allowed = {_fold(name) for name in (*INHERITED_ENV_VARS, "MCP_CONFIGURED_VAR", "SYSTEMROOT")}
    assert names <= allowed | names_added_by_the_child()
    assert "MCP_CONFIGURED_VAR" in names


def test_provider_key_names_are_never_inherited() -> None:
    """The same rule on a fake environment, for the key names of every preset provider."""
    fake_environ = {
        "PATH": "/usr/bin",
        "GEMINI_API_KEY": FAKE_KEY,
        "GOOGLE_API_KEY": FAKE_KEY,
        "NVIDIA_API_KEY": FAKE_KEY,
        "OPENAI_API_KEY": FAKE_KEY,
        "ANTHROPIC_API_KEY": FAKE_KEY,
        "AWS_SECRET_ACCESS_KEY": FAKE_KEY,
        "LM_CHAT_STORAGE_PATH": "/home/x/.lm_chat",
    }

    env = server_environment({}, fake_environ)

    assert FAKE_KEY not in env.values()
    assert set(env) <= set(INHERITED_ENV_VARS)


def test_only_the_servers_own_config_can_hand_it_a_secret() -> None:
    """A key reaches a server only when the user puts it in that server's config."""
    env = server_environment({"SERVER_TOKEN": "configured"}, {"OPENAI_API_KEY": FAKE_KEY})
    assert env == {"SERVER_TOKEN": "configured"}
