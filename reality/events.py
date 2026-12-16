"""The five comparisons and the rules for passing them."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from ripple_engine.conventions import CategoryGroup, FloatArray
from ripple_engine.types import Codes, IntArray, Snapshot

from pipeline.crosswalks.spending import accounts_names
from reality import EVENTS, model
from reality import measured as seen

FACTOR = 2.0  # prices: between half and twice what was measured
JOBS_WITHIN = 0.25  # of the measured job losses
TOP_INDUSTRIES = 5
TOP_CATEGORIES = 3
REFINERIES, APPLIANCES, BANKS, TELLERS = "324", "335", "521CI", "43-3071"
CUSHIONS = ("under a month", "1 to 3 months", "3 to 6 months", "6 months or more")

Tables = Mapping[str, pd.DataFrame]


@dataclass(frozen=True)
class Row:
    """One number from the model next to the one measured, as shares. low, high: its range."""

    what: str
    model: float
    measured: float
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class Outcome:
    name: str
    rule: str
    passed: bool
    rows: tuple[Row, ...]


@cache
def facts() -> dict[str, Any]:
    found: dict[str, Any] = yaml.safe_load((Path(__file__).parent / "events.yaml").read_text())
    return found


def _quarters(start: list[int], end: list[int]) -> int:
    return (end[0] - start[0]) * 4 + end[1] - start[1]


def _place(codes: Codes, wanted: str) -> int:
    return [one.code for one in codes].index(wanted)


def _columns(rows: tuple[Row, ...]) -> tuple[FloatArray, FloatArray]:
    return np.array([row.model for row in rows]), np.array([row.measured for row in rows])


def _table(tables: Tables, name: str) -> pd.DataFrame:
    if name not in tables:
        raise seen.MissingDataError(f"the table {name} hasn't been made")
    return tables[name]


def within_factor(predicted: FloatArray, actual: FloatArray) -> bool:
    """Same sign, and neither more than twice the other."""
    ratio = np.divide(predicted, actual, out=np.full_like(actual, np.nan), where=actual != 0)
    return bool(((ratio >= 1 / FACTOR) & (ratio <= FACTOR)).all())


def same_order(predicted: FloatArray, actual: FloatArray) -> bool:
    return bool((np.argsort(-predicted) == np.argsort(-actual)).all())


# --- prices ---


def petrol_rows(
    snapshot: Snapshot, tables: Tables, start: list[int], end: list[int], speed: float
) -> tuple[Row, ...]:
    """Price rises in the categories that contain most petrol, over those of everything else.

    Everything else is what isn't food or fuel, so that other causes of rising prices cancel out
    on both sides.
    """
    prices = _table(tables, "consumer_prices")
    moved = seen.rise(
        _table(tables, "producer_prices"), facts()["petrol"]["refinery_price"],
        (start[0], start[1]), (end[0], end[1]),
    )  # fmt: skip
    refineries = _place(snapshot.meta.industries, REFINERIES)
    p, foreign = model.prices_after(
        snapshot, refineries, moved, moved, speed, _quarters(start, end)
    )
    rises = model.category_rises(snapshot, p, foreign)
    names = [one.code for one in snapshot.meta.spending_categories]
    group = snapshot.bridge.category_group
    plain = ~np.isin(group, (CategoryGroup.GROCERIES, CategoryGroup.EATING_OUT))
    plain[names.index("fuel")] = False
    weight = np.where(plain, model.spending(snapshot), 0.0)
    ordinary = float(weight @ rises / weight.sum())

    def actual(series: str) -> float:
        return seen.rise(prices, series, (start[0], start[1]), (end[0], end[1]))

    usual = actual(CORE)
    series: dict[str, str] = facts()["consumer_prices"]
    places = np.array([names.index(name) for name in series])
    content = model.content(snapshot, refineries)
    most: IntArray = places[np.argsort(-content[places])[:TOP_CATEGORIES]]
    return tuple(
        Row(
            snapshot.meta.spending_categories[place].label,
            float(rises[place] - ordinary),
            actual(series[names[place]]) - usual,
        )
        for place in most
    )


CORE = "CUUR0000SA0L1E"  # consumer prices of everything but food and energy


def petrol(snapshot: Snapshot, tables: Tables, params: Mapping[str, float]) -> Outcome:
    event = facts()["petrol"]
    rows = petrol_rows(
        snapshot, tables, event["start"], event["end"], params["prices.adjustment_speed"]
    )
    ours, theirs = _columns(rows)
    return Outcome(
        EVENTS["petrol"],
        "The three kinds of spending that use most petrol rise in the same order as measured, "
        "and each by between half and twice as much.",
        same_order(ours, theirs) and within_factor(ours, theirs),
        rows,
    )


def price_speed(
    snapshot: Snapshot, tables: Tables, lowest: float, highest: float, steps: int = 76
) -> float:
    """The speed of price changes that fits an earlier petrol rise best, by least squares."""
    event = facts()["petrol"]
    speeds = np.linspace(lowest, highest, steps)
    misses = []
    for speed in speeds:
        ours, theirs = _columns(
            petrol_rows(
                snapshot, tables, event["earlier_start"], event["earlier_end"], float(speed)
            )
        )
        misses.append(float(((ours - theirs) ** 2).sum()))
    return float(speeds[int(np.argmin(misses))])


def washing_machines(snapshot: Snapshot, tables: Tables, params: Mapping[str, float]) -> Outcome:
    """Foreign appliances cost the tariff more, and makers at home pay more for foreign parts."""
    event = facts()["washing_machines"]
    start, end = event["start"], event["end"]
    place = _place(snapshot.meta.industries, APPLIANCES)
    p, foreign = model.prices_after(
        snapshot, place, event["tariff"], None,
        params["prices.adjustment_speed"], _quarters(start, end),
    )  # fmt: skip
    imported = snapshot.economy.import_share[place]
    ours = float((1 - imported) * p[place] + imported * foreign[place]) - 1
    theirs = seen.rise(
        _table(tables, "consumer_prices"), event["price"],
        (start[0], start[1]), (end[0], end[1]),
    )  # fmt: skip
    return Outcome(
        EVENTS["washing_machines"],
        "Prices move the same way, and by between half and twice as much. The model only knows "
        "appliances as a whole, so a miss shows the limits of data by industry.",
        within_factor(np.array([ours]), np.array([theirs])),
        (Row("Laundry machines", ours, theirs),),
    )


# --- jobs ---


def lockdown(snapshot: Snapshot, tables: Tables, params: Mapping[str, float]) -> Outcome:
    event = facts()["lockdown"]
    start, end = ((one[0], one[1]) for one in (event["start"], event["end"]))
    accounts = {one.code: accounts_names()[one.code] for one in snapshot.meta.spending_categories}
    codes = [one.code for one in snapshot.meta.industries]
    change = seen.spending_changes(_table(tables, "monthly_spending"), accounts, start, end)
    jobs = _table(tables, "monthly_jobs")
    before, after = (seen.jobs_by_industry(jobs, month, codes) for month in (start, end))
    ours = model.jobs_after_spending_falls(snapshot, change) * before
    theirs = after - before
    known = np.flatnonzero(np.isfinite(theirs))
    worst = known[np.argsort(theirs[known])[:TOP_INDUSTRIES]]
    predicted = known[np.argsort(ours[known])[:TOP_INDUSTRIES]]
    near = np.abs(ours[worst] - theirs[worst]) <= JOBS_WITHIN * np.abs(theirs[worst])
    return Outcome(
        EVENTS["lockdown"],
        "Given what people stopped buying, the five industries that lose most jobs are the same, "
        "in the same order, and each loss is within 25% of the one measured.",
        bool(near.all()) and worst.tolist() == predicted.tolist(),
        tuple(
            Row(
                snapshot.meta.industries[place].label,
                float(ours[place] / before[place]),
                float(theirs[place] / before[place]),
            )
            for place in worst
        ),
    )


def tellers(snapshot: Snapshot, tables: Tables, params: Mapping[str, float]) -> Outcome:
    branches = _table(tables, "bank_branches").set_index("year")["branches"]
    jobs = _table(tables, "bank_tellers").set_index("year")["tellers"]
    first, last = int(jobs.index.min()), int(jobs.index.max())
    if first == last or not {first, last} <= set(branches.index):
        raise seen.MissingDataError("tellers and branches need the same two years")
    growth = float(branches[last] / branches[first]) - 1
    ours = model.jobs_after_machines(
        snapshot,
        _place(snapshot.meta.industries, BANKS),
        _place(snapshot.meta.occupations, TELLERS),
        growth,
    )
    theirs = float(jobs[last] / jobs[first]) - 1
    return Outcome(
        EVENTS["tellers"],
        "Given the growth in bank branches, the number of tellers moves the same way as measured.",
        bool(np.sign(ours) == np.sign(theirs)),
        (Row(f"Bank tellers, {first} to {last}", ours, theirs),),
    )


# --- households ---


def payments(snapshot: Snapshot, homes: pd.DataFrame, seed: int = 1, draws: int = 500) -> Outcome:
    share, low, high = seen.spent_of_payment(homes, seed, draws)
    by_cushion, weight = model.spent_of_payment(snapshot)
    ours = np.concatenate([[float(np.nansum(by_cushion * weight) / weight.sum())], by_cushion])
    if not np.isfinite(share[0]):
        raise seen.MissingDataError("too few households reported a payment")
    known = np.isfinite(share) & np.isfinite(ours)
    bands = np.flatnonzero(known[1:]) + 1
    return Outcome(
        EVENTS["payments"],
        "The share of a payment spent within three months is inside the range measured, and "
        "households rank the same by how long their savings would last.",
        bool(low[0] <= ours[0] <= high[0]) and same_order(ours[bands], share[bands]),
        tuple(
            Row(label, float(ours[i]), float(share[i]), float(low[i]), float(high[i]))
            for i, label in enumerate(
                ("All households", *(f"Savings for {one}" for one in CUSHIONS))
            )
            if known[i]
        ),
    )


Event = Callable[[Snapshot, Tables, Mapping[str, float]], Outcome]
FROM_TABLES: Mapping[str, Event] = {
    "petrol": petrol,
    "washing_machines": washing_machines,
    "lockdown": lockdown,
    "tellers": tellers,
}
