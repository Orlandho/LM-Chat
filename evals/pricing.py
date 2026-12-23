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
    """USD per million tokens. The long tier applies when a prompt exceeds ``long_prompt_over`` tokens.

    Without a cache price, a cache read costs the input rate and a cache write twice that,
    the highest rate any listed provider charges for one. ``us_inference`` multiplies every
    rate when the request runs in the US region
    (https://platform.claude.com/docs/en/manage-claude/data-residency).
    """

    input: float
    output: float
    long_prompt_over: int | None = None
    long_input: float = 0.0
    long_output: float = 0.0
    source: str = ""
    checked_on: str = ""
    cache_read: float | None = None
    cache_write: float | None = None
    long_cache_read: float | None = None
    long_cache_write: float | None = None
    us_inference: float = 1.0

    def cost(
        self, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0, cache_write_tokens: int = 0
    ) -> float:
        """Cost in USD of one request. The cache counts are parts of ``input_tokens``."""
        rate_in, rate_out, read, write = self.input, self.output, self.cache_read, self.cache_write
        if self.long_prompt_over is not None and input_tokens > self.long_prompt_over:
            rate_in, rate_out = self.long_input, self.long_output
            read, write = self.long_cache_read, self.long_cache_write
        dollars = (
            (input_tokens - cache_read_tokens - cache_write_tokens) * rate_in
            + cache_read_tokens * (rate_in if read is None else read)
            + cache_write_tokens * (2 * rate_in if write is None else write)
            + output_tokens * rate_out
        )
        return dollars / _MILLION

    def worst_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Cost in USD when it is not known how much of the prompt was cached.

        With a cache-write price, the whole prompt could be written to the cache.
        """
        plain = self.cost(input_tokens, output_tokens)
        if self.cache_write is None:
            return plain
        return max(plain, self.cost(input_tokens, output_tokens, 0, input_tokens))


FREE = Price(0.0, 0.0, source="local server")


def _rate(entry: JsonObject, name: str) -> float | None:
    return float(cast("float", entry[name])) if name in entry else None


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
                cache_read=_rate(entry, "cache_read"),
                cache_write=_rate(entry, "cache_write"),
                long_cache_read=_rate(entry, "long_cache_read"),
                long_cache_write=_rate(entry, "long_cache_write"),
                us_inference=_rate(entry, "us_inference") or 1.0,
            )
    raise PriceError(f"no price for {provider}/{model} on {day}; add it to {path.name} with its source")


class CostBudget:
    """Money spent by one run, against a cap checked before every request."""

    def __init__(self, price: Price, max_usd: float) -> None:
        self.price = price
        self.max_usd = max_usd
        self.spent = 0.0
        self.exceeded = False
        self._us_seen = False

    def allows(self, input_tokens: int, max_output_tokens: int) -> bool:
        """Whether the worst case of the next request fits; a refusal marks the run as over budget."""
        worst = self._region_factor(None) * self.price.worst_cost(input_tokens, max_output_tokens)
        if self.spent + worst > self.max_usd:
            self.exceeded = True
        return not self.exceeded

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        *,
        inference_geo: str | None = None,
    ) -> float:
        """Record a finished request and return its cost. ``inference_geo`` is the region it reported."""
        cost = self.price.cost(input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
        return self._charge(cost, inference_geo)

    def add_worst(self, input_tokens: int, output_tokens: int, *, inference_geo: str | None = None) -> float:
        """Record a request whose use of the cache is unknown, and return its worst cost."""
        return self._charge(self.price.worst_cost(input_tokens, output_tokens), inference_geo)

    def _charge(self, cost: float, inference_geo: str | None) -> float:
        cost *= self._region_factor(inference_geo)
        self.spent += cost
        return cost

    def _region_factor(self, inference_geo: str | None) -> float:
        """1 only for a request that reported "global" in a run where none reported "us"."""
        self._us_seen = self._us_seen or inference_geo == "us"
        if inference_geo == "global" and not self._us_seen:
            return 1.0
        return max(1.0, self.price.us_inference)
