"""What an attempt cost, from the prices providers had posted on the day."""

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import Field
from ripple_engine.types import NonEmpty, Record

from trials.models import Usage

PRICES = Path(__file__).parents[1] / "prices" / "ai_price_lists.yaml"
_PER = 1_000_000
Price = Annotated[float, Field(ge=0)]


class Rates(Record):
    """Dollars per million tokens."""

    input: Price
    cached_input: Price
    cache_write: Price
    output: Price


class LongRates(Rates):
    above: Annotated[int, Field(gt=0)]  # tokens in one prompt, cached ones included


class PostedPrice(Rates):
    """As posted on a provider's public page, for one model."""

    provider: NonEmpty
    version: NonEmpty
    long: LongRates | None = None  # for the whole of any request with a longer prompt
    read_on: date
    page: Annotated[str, Field(pattern=r"^https://")]


def read_prices(path: Path = PRICES) -> tuple[PostedPrice, ...]:
    entries = yaml.safe_load(path.read_text())["prices"]
    return tuple(PostedPrice.model_validate(entry) for entry in entries)


def price_on(prices: Sequence[PostedPrice], version: str, day: date) -> PostedPrice:
    """The latest price read on or before the day."""
    known = [price for price in prices if price.version == version and price.read_on <= day]
    if not known:
        raise ValueError(f"no posted price for {version} on {day}: add it to {PRICES.name}")
    return max(known, key=lambda price: price.read_on)


def cost(usage: Usage, price: PostedPrice) -> float:
    """Dollars for the tokens used in one request."""
    prompt = usage.input + usage.cached_input + usage.cache_write
    rates = price.long if price.long and prompt > price.long.above else price
    total = 0.0
    for kind in Usage.model_fields:
        total += float(getattr(usage, kind)) * float(getattr(rates, kind))
    return total / _PER
