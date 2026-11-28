"""Token -> USD cost tracking. Prices are configuration, not truth: verify them before quoting numbers."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .types import Usage

log = logging.getLogger("cost")


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float


# USD per million tokens. Placeholders: check Anthropic's pricing page and override via MODEL_PRICES_JSON.
DEFAULT_PRICES: dict[str, Price] = {
    "claude-sonnet-5-5": Price(3.0, 15.0),
    "claude-haiku-5-5": Price(1.0, 5.0),
    "deepseek-chat": Price(0.28, 0.42),  # placeholder: check DeepSeek's pricing page
}


def estimate_cost(model: str, usage: Usage, prices: dict[str, Price] | None = None) -> float:
    table = prices if prices is not None else DEFAULT_PRICES
    price = table.get(model)
    if price is None:
        log.warning("no price configured for model", extra={"model": model})
        return 0.0
    return (
        usage.input_tokens * price.input_per_mtok + usage.output_tokens * price.output_per_mtok
    ) / 1_000_000
