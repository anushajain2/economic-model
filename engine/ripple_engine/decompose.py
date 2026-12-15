"""Split a result into the ways it came about: lost pay, prices, profits, government and so on."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields
from itertools import permutations
from types import MappingProxyType

import numpy as np

from ripple_engine.conventions import FloatArray
from ripple_engine.params import Params
from ripple_engine.run import run_baseline, simulate
from ripple_engine.scenario import Scenario
from ripple_engine.setup import Channels, prepare
from ripple_engine.types import Snapshot
from ripple_engine.uncertainty import HEADLINES

DIRECT = "direct"  # what AI does by itself, before any of the other effects
CHANNELS = tuple(item.name for item in fields(Channels))
CHANNEL_LABELS = MappingProxyType(
    {
        DIRECT: "AI doing part of the work",
        "spending": "Households changing what they spend",
        "prices": "Lower costs passed on in prices",
        "dividends": "Profits paid out to owners",
        "ai_spending": "Companies paying for AI",
        "government": "Taxes and payments",
        "job_switching": "People finding other work",
    }
)

type Results = Mapping[str, FloatArray]
type Evaluate = Callable[[frozenset[str]], Results]


def contributions(
    evaluate: Evaluate, channels: Sequence[str], orders: Iterable[Sequence[str]]
) -> dict[str, dict[str, FloatArray]]:
    """What each channel adds to each result, averaged over the orders.

    evaluate: results with only some channels on. In one order, a channel adds
    (result with it and those before it) - (result with those before it). Whatever is left
    with every channel off is the direct effect. Averaged over every possible order, this is
    the Shapley value. Invariant: contributions sum to the result with everything on.
    """
    known: dict[frozenset[str], Results] = {}

    def result(on: frozenset[str]) -> Results:
        if on not in known:
            known[on] = evaluate(on)
        return known[on]

    start = result(frozenset())
    totals = {
        one: {name: np.zeros_like(value) for name, value in start.items()} for one in channels
    }
    count = 0
    for order in orders:
        if sorted(order) != sorted(channels):
            raise ValueError(f"an order must name every channel once: {order}")
        count += 1
        on: frozenset[str] = frozenset()
        for channel in order:
            before, after = result(on), result(on | {channel})
            for name in start:
                totals[channel][name] += after[name] - before[name]
            on |= {channel}
    averages = {
        one: {name: value / count for name, value in parts.items()} for one, parts in totals.items()
    }
    return {DIRECT: dict(start)} | averages


def every_order(channels: Sequence[str] = CHANNELS) -> Iterable[Sequence[str]]:
    """With six channels this needs all 64 combinations, few enough to run them all, so the
    average is exact and not a sample."""
    return permutations(channels)


def channel_effects(
    snapshot: Snapshot,
    scenario: Scenario,
    params: Params,
    seed: int,
    orders: Iterable[Sequence[str]] | None = None,
    keep: Sequence[str] = HEADLINES,
) -> dict[str, dict[str, FloatArray]]:
    """Contributions to scenario minus baseline, by channel and trace id.

    orders: left out, one fixed order is used, in which a channel's share depends on those
    before it. The app says so.
    """
    normal = run_baseline(snapshot, scenario, params, seed, keep_spending=True)

    def evaluate(on: frozenset[str]) -> Results:
        switches = Channels(**{name: name in on for name in CHANNELS})
        changed = simulate(prepare(snapshot, scenario, params, switches), seed, normal.quarters)
        return {name: changed[name] - normal.series[name] for name in keep}

    return contributions(evaluate, CHANNELS, [CHANNELS] if orders is None else orders)
