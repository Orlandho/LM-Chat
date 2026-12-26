# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The programs that a scene keeps, and which ones may run (LMCHAT-143). ``usd_logic`` reads them. No pxr."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Program:
    """A program that a scene has."""

    path: str
    code: str

    @property
    def digest(self) -> str:
        """See ``code_digest``."""
        return code_digest(self.code)


def code_digest(code: str) -> str:
    """Tells ``code`` from any other: what the user approved, and what may run."""
    return hashlib.sha256(code.encode("utf-8", "surrogatepass")).hexdigest()


class ApprovedPrograms:
    """The programs that the user approved since the host started. Only these may run.

    Each one is its digest, so another code at the same path is another program.
    """

    def __init__(self) -> None:
        self._digests: set[str] = set()

    def add(self, code: str) -> None:
        """The user approved ``code``."""
        self._digests.add(code_digest(code))

    def covers(self, program: Program) -> bool:
        """Whether the user approved the code of ``program``."""
        return program.digest in self._digests
