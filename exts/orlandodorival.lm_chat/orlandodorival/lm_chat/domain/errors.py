# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Error types shared by every v2 layer.

Rule: an operation that fails raises one of these. No layer reports failure by
returning a status dict or a boolean flag.
"""

from __future__ import annotations

from enum import StrEnum


class LMChatError(Exception):
    """Base class for every error raised by the v2 core."""


class ConfigError(LMChatError):
    """Invalid or unreadable configuration."""


class ProviderErrorKind(StrEnum):
    """Normalized cause of a provider failure.

    REFUSAL (the model declined the request) and OUTPUT_LIMIT (it reached the output token
    limit without a usable answer) come from the model; the server and the connection worked.
    """

    REFUSAL = "refusal"
    OUTPUT_LIMIT = "output_limit"
    AUTH = "auth"
    NOT_FOUND = "not_found"
    BAD_REQUEST = "bad_request"
    CONTEXT_LENGTH = "context_length"
    RATE_LIMIT = "rate_limit"
    SERVER = "server"
    NETWORK = "network"
    TIMEOUT = "timeout"
    PROTOCOL = "protocol"
    UNKNOWN = "unknown"


class ProviderErrorCause(StrEnum):
    """What a failure is about, where its kind does not say it and the user can do something else for it."""

    NO_CREDIT = "no_credit"
    """The account has no money left, or reached its own spending limit. Waiting a moment does not help."""
    NO_TOOLS = "no_tools"
    """The model, or the way in which its server runs it, cannot call tools."""
    NOT_ALLOWED = "not_allowed"
    """The server knows the key, which may not do this. HTTP 403 says the same without a cause."""


class ProviderError(LMChatError):
    """A provider call failed outside of a stream (for example, listing models).

    ``message`` is human-readable and never contains secrets.
    """

    def __init__(
        self,
        kind: ProviderErrorKind,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        cause: ProviderErrorCause | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status
        self.retryable = retryable
        self.cause = cause


class SceneError(LMChatError):
    """Base class for scene gateway failures."""


class SceneUnavailableError(SceneError):
    """No stage is open, or the stage cannot be reached."""


class SceneUnsupportedError(SceneError):
    """This version of the host lacks something that the request needs.

    The message says what is missing and what still works, and is returned to the model.
    """


class PrimNotFoundError(SceneError):
    """The requested prim path does not exist on the stage."""

    def __init__(self, path: str) -> None:
        super().__init__(f"prim not found: {path}")
        self.path = path


class SceneApplyError(SceneError):
    """A batch of scene operations failed.

    ``failed_index`` is the position of the failing op in the batch.
    ``rolled_back`` is True when every op applied before it was reverted, so the
    stage is unchanged; False means the revert itself failed.
    """

    def __init__(self, failed_index: int, reason: str, *, rolled_back: bool) -> None:
        super().__init__(f"scene op #{failed_index} failed: {reason}")
        self.failed_index = failed_index
        self.reason = reason
        self.rolled_back = rolled_back


class ToolError(LMChatError):
    """Base class for tool failures. The message is returned to the model."""


class ToolArgumentError(ToolError):
    """Tool arguments are missing, malformed, or of the wrong type."""


class ToolExecutionError(ToolError):
    """A tool ran and failed for an expected reason (for example, a scene op failed)."""
