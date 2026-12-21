# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Token prices (``prices.json``) and the per-run cost cap."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import cast

from orlandodorival.lm_chat.domain.values import JsonObject, parse_json_object

from . import EVALS_DIR

PRICES_PATH = EVALS_DIR / "prices.json"
LOCAL_PROVIDERS = frozenset({"lm_studio", "ollama"})
_MILLION = 1_000_000


class PriceError(LookupError):
    """No current price for a paid model, so its cost cannot be capped."""


@dataclass(frozen=True, slots=True)
class Price:
    """USD per million tokens. The long tier applies when a prompt exceeds ``long_prompt_over`` tokens."""

    input: float
    output: float
    long_prompt_over: int | None = None
    long_input: float = 0.0
    long_output: float = 0.0
    source: str = ""
    checked_on: str = ""

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Cost in USD of one request."""
        rate_in, rate_out = self.input, self.output
        if self.long_prompt_over is not None and input_tokens > self.long_prompt_over:
            rate_in, rate_out = self.long_input, self.long_output
        return (input_tokens * rate_in + output_tokens * rate_out) / _MILLION


FREE = Price(0.0, 0.0, source="local server")


def find_price(provider: str, model: str, on: date, path: Path = PRICES_PATH) -> Price:
    """The price of ``model`` on the day ``on``; local servers are free.

    Raises:
        PriceError: the table has no entry for that model and day.
    """
    if provider in LOCAL_PROVIDERS:
        return FREE
    table = parse_json_object(path.read_text(encoding="utf-8"))
    day = on.isoformat()
    for entry in cast("list[JsonObject]", table["models"]):
        if entry["provider"] != provider or entry["model"] != model:
            continue
        if str(entry.get("valid_from", "")) <= day <= str(entry.get("valid_until", "9999-12-31")):
            over = entry.get("long_prompt_over")
            return Price(
                input=float(cast("float", entry["input"])),
                output=float(cast("float", entry["output"])),
                long_prompt_over=over if isinstance(over, int) else None,
                long_input=float(cast("float", entry.get("long_input", 0.0))),
                long_output=float(cast("float", entry.get("long_output", 0.0))),
                source=str(entry["source"]),
                checked_on=str(entry["checked_on"]),
            )
    raise PriceError(f"no price for {provider}/{model} on {day}; add it to {path.name} with its source")


class CostBudget:
    """Money spent by one run, against a cap checked before every request."""

    def __init__(self, price: Price, max_usd: float) -> None:
        self.price = price
        self.max_usd = max_usd
        self.spent = 0.0
        self.exceeded = False

    def allows(self, input_tokens: int, max_output_tokens: int) -> bool:
        """Whether the worst case of the next request fits; a refusal marks the run as over budget."""
        if self.spent + self.price.cost(input_tokens, max_output_tokens) > self.max_usd:
            self.exceeded = True
        return not self.exceeded

    def add(self, input_tokens: int, output_tokens: int) -> float:
        """Record a finished request and return its cost."""
        cost = self.price.cost(input_tokens, output_tokens)
        self.spent += cost
        return cost
