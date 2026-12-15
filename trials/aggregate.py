"""From grades to the share of working time AI saves, with its range and its cost."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from ripple_engine.conventions import FloatArray
from ripple_engine.types import IntArray

from trials.models import USABLE, Attempt, Grade, HumanBaseline, WorkSample

MINUTES_PER_HOUR = 60
DRAWS = 1_000
LOW, HIGH = 10, 90  # percentiles of the range


def time_saved(success: FloatArray, redo: FloatArray, wasted: FloatArray) -> FloatArray:
    """s = p(1 - r) - (1 - p)k, share of a person's time that AI saves.

    success: p, share of attempts that are usable. redo: r, time to check and fix a usable one,
    as a share of doing the work yourself. wasted: k, time lost checking one that isn't usable.
    """
    return success * (1 - redo) - (1 - success) * wasted


def cost_per_hour_saved(cost: float, saved: float, hours: float) -> float:
    """Dollars for every hour of work AI saves. Infinite when it saves none.

    cost: of one attempt, whether it is usable or not. hours: a person takes to do the work.
    """
    return cost / (saved * hours) if saved > 0 else float("inf")


@dataclass(frozen=True, eq=False)
class Results:
    """One row for each grade that counts, [G] each."""

    activity: IntArray
    system: IntArray
    sample: IntArray
    weight: FloatArray  # an attempt's grades share a weight of 1
    usable: FloatArray  # 1 or 0
    redo: FloatArray  # check and fix time / the person's time
    check: FloatArray  # check time / the person's time
    cost: FloatArray  # dollars for the attempt
    hours: FloatArray  # the person's time


def collect(
    activities: Sequence[str],
    systems: Sequence[str],
    samples: Sequence[WorkSample],
    baselines: Sequence[HumanBaseline],
    attempts: Sequence[Attempt],
    grades: Sequence[Grade],
    trusted: Mapping[str, bool],
) -> Results:
    """Match grades with attempts and people's times.

    People's grades replace the AI grader's. The AI grader counts alone only in activities where
    `trusted` says it agrees with people. Attempts without a grade that counts are an error.
    """
    sample_of = {one.id: (i, one) for i, one in enumerate(samples)}
    times: dict[str, list[float]] = {}
    for baseline in baselines:
        times.setdefault(baseline.sample_id, []).append(baseline.minutes)
    by_target: dict[str, list[Grade]] = {}
    for grade in grades:
        by_target.setdefault(grade.target_id, []).append(grade)
    rows, waiting = [], []
    for attempt in attempts:
        number, sample = sample_of[attempt.sample_id]
        if attempt.sample_id not in times:
            raise ValueError(f"nobody has done sample {attempt.sample_id} yet")
        person = float(np.mean(times[attempt.sample_id]))
        given = by_target.get(attempt.id, [])
        counted = [grade for grade in given if grade.grader_kind == "human"]
        if not counted and trusted.get(sample.activity_id, False):
            counted = given
        if not counted:
            waiting.append(attempt.id)
        for grade in counted:
            rows.append(
                (
                    activities.index(sample.activity_id),
                    systems.index(attempt.system_id),
                    number,
                    1 / len(counted),
                    float(grade.rating in USABLE),
                    (grade.check_minutes + grade.fix_minutes) / person,
                    grade.check_minutes / person,
                    attempt.cost_usd,
                    person / MINUTES_PER_HOUR,
                )
            )
    if waiting:
        raise ValueError(f"{len(waiting)} attempts need a person's grade, such as {waiting[0]}")
    columns = list(zip(*rows, strict=True))
    first, second, third = (np.array(column, dtype=np.int64) for column in columns[:3])
    rest = [np.array(column, dtype=np.float64) for column in columns[3:]]
    return Results(first, second, third, *rest)


def savings(results: Results, weight: FloatArray, n_activities: int, n_systems: int) -> FloatArray:
    """s by activity and system, [D, systems]; NaN where nothing was tested.

    weight: of each grade, [G], usually `results.weight`.
    """
    cell = results.activity * n_systems + results.system

    def total(values: FloatArray) -> FloatArray:
        return np.bincount(cell, weights=values, minlength=n_activities * n_systems)

    def average(values: FloatArray, among: FloatArray) -> FloatArray:
        count = total(among)
        return np.divide(total(among * values), count, out=np.zeros_like(count), where=count > 0)

    good, bad = weight * results.usable, weight * (1 - results.usable)
    share = time_saved(
        average(results.usable, weight), average(results.redo, good), average(results.check, bad)
    )
    tested = total(weight) > 0
    return np.where(tested, share, np.nan).reshape(n_activities, n_systems)


def level_system(saving: FloatArray, hours: FloatArray) -> int:
    """The one system that saves most time over everything tested, weighted by hours.

    Only activities that every system attempted count. Picking the best system activity by
    activity would mistake luck for skill. saving: [D, systems]. hours: [D].
    """
    complete = ~np.isnan(saving).any(axis=1)
    if not complete.any() or hours[complete].sum() <= 0:
        raise ValueError("no activity was attempted by every system")
    weight = hours[complete] / hours[complete].sum()
    return int(np.argmax(weight @ saving[complete]))


@dataclass(frozen=True, eq=False)
class Measured:
    """What the level system saves on each tested activity. NaN elsewhere."""

    system: int
    saving: FloatArray  # [D, 3]
    cost_per_hour: FloatArray  # [D]
    spread: FloatArray  # lowest and highest system, [D, 2]


def measure(
    results: Results, hours: FloatArray, n_systems: int, seed: int, draws: int = DRAWS
) -> Measured:
    """Central savings, and a range from redrawing samples and grades.

    Each draw picks as many samples as there were for an activity, with replacement, and then as
    many of each sample's grades. The range is the 10th to 90th percentile of the draws.
    """
    n = hours.size
    table = savings(results, results.weight, n, n_systems)
    best = level_system(table, hours)
    own = results.system == best
    rows = np.flatnonzero(own)
    saving = np.full((n, 3), np.nan)
    price = np.full(n, np.nan)
    rng = np.random.default_rng(seed)
    for activity in np.unique(results.activity[rows]):
        here = rows[results.activity[rows] == activity]
        central = float(table[activity, best])
        drawn = _redraw(results, here, rng, draws)
        low, high = np.percentile(drawn, [LOW, HIGH])
        saving[activity] = min(low, central), central, max(high, central)
        share = results.weight[here] / results.weight[here].sum()
        price[activity] = cost_per_hour_saved(
            float(share @ results.cost[here]), central, float(share @ results.hours[here])
        )
    spread = np.full((n, 2), np.nan)
    tested = ~np.isnan(table).all(axis=1)
    spread[tested] = np.column_stack(
        [np.nanmin(table[tested], axis=1), np.nanmax(table[tested], axis=1)]
    )
    return Measured(best, saving, price, spread)


def _redraw(results: Results, rows: IntArray, rng: np.random.Generator, draws: int) -> FloatArray:
    """s of one activity in each draw, [draws]."""
    samples = [rows[results.sample[rows] == one] for one in np.unique(results.sample[rows])]
    value = np.where(results.usable > 0, 1 - results.redo, -results.check)
    found = np.zeros(draws)
    for draw in range(draws):
        picked = [samples[i] for i in rng.integers(0, len(samples), len(samples))]
        grades = [group[rng.integers(0, group.size, group.size)] for group in picked]
        found[draw] = np.mean([value[group].mean() for group in grades])
    return found
