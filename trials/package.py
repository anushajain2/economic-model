"""Turn trial results into the numbers the model reads, and check them against plain sense."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import yaml
from pydantic import Field
from ripple_engine.adoption import occupation_saving
from ripple_engine.conventions import ActivityStatus, FloatArray, Level
from ripple_engine.types import (
    BoolArray,
    ExposureArrays,
    IntArray,
    NonEmpty,
    Record,
    SparseMatrix,
)

from pipeline.build import BaseYearData
from trials.aggregate import Measured

ANCHORS = Path(__file__).parent / "anchors.yaml"
Share = Annotated[float, Field(ge=0, le=1)]


class ReleaseError(ValueError):
    """The results can't be published as they are."""


class Anchor(Record):
    occupation: NonEmpty
    title: NonEmpty  # must appear in the occupation's own title, in case a code is wrong
    low: Share
    high: Share
    reason: NonEmpty


def join(
    measured: Measured,
    reasoned: Mapping[int, FloatArray],
    physical: BoolArray,
    neighbours: Mapping[int, IntArray],
) -> tuple[FloatArray, IntArray, FloatArray]:
    """(saving [D, 3], status [D], dollars per hour saved [D]) for every activity.

    Physical ones save nothing. Tested ones keep what was measured. The rest have a reasoned
    estimate, and the typical cost of the tested activities it rests on.
    """
    saving, cost = np.zeros((physical.size, 3)), np.full(physical.size, np.inf)
    status = np.full(physical.size, ActivityStatus.PHYSICAL, dtype=np.int64)
    tested = ~np.isnan(measured.saving[:, Level.CENTRAL]) & ~physical
    everywhere = measured.cost_per_hour[tested & np.isfinite(measured.cost_per_hour)]
    for activity in np.flatnonzero(~physical).tolist():
        if tested[activity]:
            saving[activity] = measured.saving[activity]
            status[activity] = ActivityStatus.TESTED
            cost[activity] = measured.cost_per_hour[activity]
        elif activity in reasoned:
            saving[activity] = reasoned[activity]
            status[activity] = ActivityStatus.REASONED
            near = measured.cost_per_hour[neighbours[activity]]
            known = near[np.isfinite(near)]
            known = known if known.size else everywhere
            cost[activity] = float(np.median(known)) if known.size else np.inf
        else:
            raise ReleaseError(f"activity {activity} is neither tested nor reasoned")
    return saving, status, cost


def ai_cost_share(
    weights: SparseMatrix,
    activity: IntArray,
    saving: FloatArray,
    discount: SparseMatrix,
    cost: FloatArray,
    hourly_pay: FloatArray,
) -> FloatArray:
    """phi: what AI costs for each hour it saves, as a share of that hour's pay, [O].

    The average of the activities' costs, weighted by the hours each saves in the job. Where AI
    saves nothing the share is 1, so it never pays. saving: central, [D].
    """
    used = weights.values * np.maximum(saving[activity[weights.rows]], 0) * (1 - discount.values)
    price = np.where(used > 0, cost[activity[weights.rows]], 0.0)
    n = weights.shape[1]
    hours = np.bincount(weights.cols, weights=used, minlength=n)
    dollars = np.bincount(weights.cols, weights=used * price, minlength=n)
    per_hour = np.divide(dollars, hours, out=np.zeros(n), where=hours > 0)
    share: FloatArray = np.where(hours > 0, per_hour / hourly_pay, 1.0)
    return share


def hourly_pay(base: BaseYearData) -> FloatArray:
    """What employers spend for an hour of each occupation's work, [O]."""
    labour = base.labour
    jobs = labour.emp.sum(axis=0)
    bill = (labour.emp * labour.wage).sum(axis=0)
    average = float(bill.sum() / (jobs @ labour.hours))
    hours = jobs * labour.hours
    pay: FloatArray = np.divide(bill, hours, out=np.full(hours.size, average), where=hours > 0)
    return pay


def exposure_arrays(
    base: BaseYearData,
    discounts: Sequence[SparseMatrix],
    saving: FloatArray,
    status: IntArray,
    cost: FloatArray,
) -> ExposureArrays:
    """Everything the model reads about AI at work. discounts: limits, by `Level`."""
    work, discount = base.tasks.weights, discounts[Level.CENTRAL]
    by_level = [
        occupation_saving(
            work.values, base.tasks.activity[work.rows], work.cols, saving[:, level],
            discount.values, work.shape[1],
        )
        for level in Level
    ]  # fmt: skip
    return ExposureArrays(
        task_weight=work,
        task_activity=base.tasks.activity,
        activity_saving=saving,
        activity_status=status,
        limit_discount=discount,
        limit_discount_low=discounts[Level.LOW],
        limit_discount_high=discounts[Level.HIGH],
        H=np.array(by_level).T,
        ai_cost_share=ai_cost_share(
            work,
            base.tasks.activity,
            saving[:, Level.CENTRAL],
            discount,
            cost,
            hourly_pay(base),
        ),
        kappa=base.kappa[:, Level.CENTRAL],
        kappa_low=base.kappa[:, Level.LOW],
        kappa_high=base.kappa[:, Level.HIGH],
        adoption_today=base.adoption_today,
    )


# --- plain sense ---


def read_anchors(path: Path = ANCHORS) -> tuple[Anchor, ...]:
    return tuple(Anchor.model_validate(one) for one in yaml.safe_load(path.read_text())["anchors"])


def check_anchors(
    anchors: Sequence[Anchor], occupations: Sequence[str], titles: Sequence[str], could: FloatArray
) -> None:
    """Stop a release when a job's saving is outside the band plain reasoning gives it.

    could: H at the central level, [O].
    """
    wrong = []
    for one in anchors:
        if one.occupation not in occupations:
            wrong.append(f"{one.title} ({one.occupation}) isn't among the occupations")
            continue
        place = occupations.index(one.occupation)
        if one.title.lower() not in titles[place].lower():
            wrong.append(f"{one.occupation} is {titles[place]}, not {one.title}")
        if not one.low <= could[place] <= one.high:
            wrong.append(f"{one.title}: {could[place]:.2f}, expected {one.low} to {one.high}")
    if wrong:
        raise ReleaseError("; ".join(wrong))
