# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the provider tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest_asyncio

from .fake_server import FakeServer, close_tracked


@pytest_asyncio.fixture(autouse=True)
async def _close_providers() -> AsyncIterator[None]:
    yield
    await close_tracked()


@pytest_asyncio.fixture
async def server() -> AsyncIterator[FakeServer]:
    fake = FakeServer()
    await fake.start()
    try:
        yield fake
    finally:
        await fake.stop()
