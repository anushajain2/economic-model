"""What unemployment benefit every worker would get, under the law of their state, and who is
already getting it."""

from dataclasses import dataclass

import numpy as np
from ripple_engine.conventions import WEEKS_PER_QUARTER, FloatArray, Status
from ripple_engine.government import weekly_benefit
from ripple_engine.types import BoolArray, IntArray, RulesArrays


class ClaimError(ValueError):
    """The benefits paid can't come from the people out of work."""


def benefit_if_laid_off(
    cash_pay: FloatArray,
    state: IntArray,
    status: IntArray,
    rules: RulesArrays,
    also: BoolArray | None = None,
) -> FloatArray:
    """Dollars a week, [P]. People without a job to lose get none, apart from `also`, such as
    people who lost one. cash_pay: a quarter's wages, or the last job's."""
    weekly = weekly_benefit(cash_pay / WEEKS_PER_QUARTER, state, rules, 1.0)
    entitled = status == Status.EMPLOYED
    paid: FloatArray = np.where(entitled if also is None else entitled | also, weekly, 0.0)
    return paid


@dataclass(frozen=True, eq=False)
class Claims:
    weekly: FloatArray  # dollars a week: if laid off, or of the claim, [P]
    weeks: IntArray  # weeks of benefit left, [P]
    take_up: float  # share of people who lose a job and can claim that do


def starting_claims(
    out_of_work: BoolArray,
    lost_job: FloatArray,
    weekly: FloatArray,
    benefit_weeks: IntArray,
    spells: tuple[IntArray, FloatArray],
    person_weight: FloatArray,
    paid: float,
    draws: FloatArray,
) -> Claims:
    """Who is already claiming unemployment benefit, and for how many more weeks, [P].

    The main survey doesn't say who lost their job, or for how long they have been looking, so
    each person out of work claims with chance lost_job x take-up, and has been looking for a
    number of weeks drawn from `spells`. lost_job: share of job-seekers like them who lost their
    last job. weekly: their benefit. benefit_weeks: their state's longest claim. spells: weeks
    job losers have been looking, and the share of them for each. Take-up makes the benefits of
    the first quarter add up to `paid` (dollars a quarter) on average: not everyone entitled
    claims, and some are turned down. draws: [2, P].
    """
    weeks, share = spells
    share = share / share.sum()
    left = np.maximum(benefit_weeks[:, None] - weeks[None, :], 0)
    usual = np.minimum(left, WEEKS_PER_QUARTER) @ share  # weeks paid in the first quarter
    chance = np.where(out_of_work, lost_job, 0.0)
    expected = float(person_weight @ (chance * weekly * usual))
    if expected <= 0:
        raise ClaimError("nobody out of work has benefit left to claim")
    take_up = paid / expected
    if take_up > 1:
        raise ClaimError(f"{paid:,.0f} of benefits needs more than every job loser to claim")
    looked = weeks[np.minimum(np.searchsorted(share.cumsum(), draws[1]), weeks.size - 1)]
    remaining = np.maximum(benefit_weeks - looked, 0)
    claims = (draws[0] < chance * take_up) & (remaining > 0)  # used up claims are over
    return Claims(
        weekly=np.where(out_of_work & ~claims, 0.0, weekly),
        weeks=np.where(claims, remaining, 0).astype(np.int64),
        take_up=take_up,
    )
