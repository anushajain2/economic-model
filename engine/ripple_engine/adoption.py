"""Adoption: how much work AI can do, where it pays, how fast it spreads and what it costs.

Dimension letters: T task and occupation pairs, D work activities, O occupations, I industries.
"""

from dataclasses import dataclass

import numpy as np

from ripple_engine.conventions import (
    MIDPOINT,
    QUARTERS_PER_YEAR,
    ActivityStatus,
    FloatArray,
    Level,
    Unit,
)
from ripple_engine.params import Params
from ripple_engine.scenario import AiSettings, Scenario
from ripple_engine.trace import traced
from ripple_engine.types import (
    BoolArray,
    IntArray,
    Meta,
    Snapshot,
    SparseMatrix,
    by_cell,
)

# --- how much of each job AI can do ---


def task_time_weights(
    importance: FloatArray, frequency: FloatArray, task_occ: IntArray, n_occ: int
) -> FloatArray:
    """w = importance x frequency / its sum over the occupation's tasks, [T].

    Invariant: weights sum to 1 within every occupation that has tasks.
    """
    product = importance * frequency
    total = np.bincount(task_occ, weights=product, minlength=n_occ)
    empty = np.unique(task_occ[total[task_occ] <= 0])
    if empty.size:
        raise ValueError(f"the tasks of occupation {empty[0]} take no time")
    weights: FloatArray = product / total[task_occ]
    return weights


@traced(
    "exposure.occupation.{occupation}",
    label="Share of {occupation} hours AI could save",
    unit=Unit.FRACTION,
    formula_words="Time spent on each task, times the time AI saves on it, less any limits",
    formula_tex=r"H_o = \sum_t w_{o,t} \max(s_{d(t)}, 0) (1 - b_{o,t})",
    inputs=(
        "data.exposure.task_weight",
        "data.exposure.task_activity",
        "data.exposure.activity_saving",
        "data.exposure.limit_discount",
    ),
)
def occupation_saving(
    weights: FloatArray,
    task_activity: IntArray,
    task_occ: IntArray,
    activity_saving: FloatArray,
    limit_discount: FloatArray,
    n_occ: int,
) -> FloatArray:
    """H_o = sum_t w_ot x max(s_d(t), 0) x (1 - b_ot), share of hours AI saves, [O].

    weights: w, [T]. activity_saving: s, [D]. limit_discount: b, physical and legal limits, [T].
    Rule: a negative saving counts as zero, because firms don't use AI where it loses time.
    """
    saved = weights * np.maximum(activity_saving[task_activity], 0) * (1 - limit_discount)
    return np.bincount(task_occ, weights=saved, minlength=n_occ)


def usable_saving(saving: FloatArray, status: IntArray, evidence: str) -> FloatArray:
    """Savings by activity, with untested ones set to zero for `tested_only`, [D]."""
    if evidence == "tested_only":
        return np.where(status == ActivityStatus.TESTED, saving, 0.0)
    return saving


# --- where it pays ---


def ai_cost_ratio(ai_cost_share: FloatArray, cost_scale: float, ai_tax_rate: float) -> FloatArray:
    """phi_o x scale x (1 + tax): cost of AI per hour saved, as a share of that hour's pay, [O]."""
    return ai_cost_share * cost_scale * (1 + ai_tax_rate)


def cost_test(ai_cost_share: FloatArray, cost_scale: float, ai_tax_rate: float) -> BoolArray:
    """pass_o = phi_o x scale x (1 + tax) < 1: whether AI is cheaper than the worker, [O]."""
    passes: BoolArray = ai_cost_ratio(ai_cost_share, cost_scale, ai_tax_rate) < 1
    return passes


# --- how fast it spreads ---


def s_curve(
    quarter: FloatArray, peak_quarter: FloatArray | float, steepness: FloatArray | float
) -> FloatArray:
    """g = [s(k(t - m)) - s(-km)] / [s(k(peak - m)) - s(-km)], m = peak / 2, s logistic.

    Share of the way to the ceiling: 0 at quarter 0, 1 from the peak quarter on.
    steepness: k, per quarter.
    """
    middle = np.asarray(peak_quarter) * MIDPOINT

    def logistic(time: FloatArray) -> FloatArray:
        result: FloatArray = 1 / (1 + np.exp(-steepness * (time - middle)))
        return result

    start = logistic(np.zeros_like(middle))
    risen = logistic(np.minimum(quarter, peak_quarter)) - start
    result: FloatArray = np.clip(risen / (logistic(np.asarray(peak_quarter)) - start), 0, 1)
    return result


def adoption_path(
    today: FloatArray,
    ceiling: FloatArray,
    spread: FloatArray | float,
    peak_quarter: FloatArray | float,
    steepness: FloatArray | float,
    n_quarters: int,
) -> FloatArray:
    """A(t) = u + max(spread x ceiling - u, 0) x g(t), from the base year (t = 0), [Q + 1, ...].

    today: u, share of firms already using AI. ceiling: share ready to. Shapes broadcast.
    Invariants: never falls, never goes below today, and stays at today if spread is 0.
    """
    room = np.maximum(spread * ceiling - today, 0)
    return np.array(
        [
            today + room * s_curve(np.asarray(float(quarter)), peak_quarter, steepness)
            for quarter in range(n_quarters + 1)
        ]
    )


def settings_by_cell(ai: AiSettings, meta: Meta) -> tuple[FloatArray, FloatArray]:
    """Spread, and quarters to the peak, for each industry and occupation, [I, O].

    Overrides replace both for what they name. One for an occupation beats one for an industry.
    """
    shape = (len(meta.industries), len(meta.occupations))
    spread = np.full(shape, ai.spread)
    peak = np.full(shape, ai.years_to_peak * QUARTERS_PER_YEAR)
    industries = [item.code for item in meta.industries]
    occupations = [item.code for item in meta.occupations]
    for item in sorted(ai.overrides, key=lambda override: override.industry is None):
        rows = slice(None) if item.industry is None else industries.index(item.industry)
        cols = slice(None) if item.occupation is None else occupations.index(item.occupation)
        spread[rows, cols] = item.spread
        peak[rows, cols] = item.years_to_peak * QUARTERS_PER_YEAR
    return spread, peak


# --- hours and cost ---


def freed_hours(
    delta_adoption: FloatArray,
    workers: FloatArray,
    hours: FloatArray,
    saving: FloatArray,
    passes: BoolArray,
) -> FloatArray:
    """F = dA x L x h_o x H_o x pass_o, hours a quarter that AI does, [I, O].

    delta_adoption: rise since the base year, [I] or [I, O]. workers: those needed without that
    rise, not those still employed: AI keeps doing the work of people who have left. Given per
    dollar of output, the result is too. This is the total each quarter, not the newly freed.
    """
    return by_cell(delta_adoption) * workers * hours * saving * passes


def ai_spending(
    freed: FloatArray,
    hourly_wage: FloatArray,
    ai_cost_share: FloatArray,
    cost_scale: float,
    ai_tax_rate: float,
) -> tuple[FloatArray, FloatArray]:
    """AI_i = sum_o F_io x wage_io x phi_o x scale, and the tax on it, dollars, [I] each."""
    paid: FloatArray = (freed * hourly_wage * ai_cost_share * cost_scale).sum(axis=1)
    return paid, paid * ai_tax_rate


# --- for one run ---


@dataclass(frozen=True)
class AiPlan:
    """Everything about adoption that is settled before a run starts.

    could_save: share of each job's hours AI could save, [O]. saving: the part that counts
    under the scenario's evidence setting, [O]. adoption: share of firms using AI, from the base
    year on, [Q + 1, I, O]. mean_weights: each job's share of its industry's base-year
    employment, [I, O].
    """

    could_save: FloatArray
    saving: FloatArray
    passes: BoolArray
    adoption: FloatArray
    mean_weights: FloatArray
    cost_scale: float
    tax_rate: float

    def rise(self, quarter: int) -> FloatArray:
        """Rise in adoption since the base year; simulated quarters count from 0, [I, O]."""
        rise: FloatArray = self.adoption[quarter + 1] - self.adoption[0]
        return rise

    def by_industry(self, quarter: int) -> FloatArray:
        """Adoption averaged over each industry's base-year jobs, [I]."""
        average: FloatArray = (self.adoption[quarter + 1] * self.mean_weights).sum(axis=1)
        return average


def plan_ai(snapshot: Snapshot, scenario: Scenario, params: Params) -> AiPlan:
    """Apply the scenario's AI settings to the measured exposure."""
    data, ai, tax = snapshot.exposure, scenario.ai, scenario.policy.ai_usage_tax
    tasks, jobs = data.task_weight, snapshot.labour.emp
    central = data.activity_saving[:, Level.CENTRAL]
    limits = _values_at(data.limit_discount, tasks)

    def saving_from(activity_saving: FloatArray) -> FloatArray:
        activity = data.task_activity[tasks.rows]
        return occupation_saving(
            tasks.values, activity, tasks.cols, activity_saving, limits, jobs.shape[1]
        )

    spread, peak = settings_by_cell(ai, snapshot.meta)
    adoption = adoption_path(
        by_cell(data.adoption_today),
        by_cell(data.kappa),
        spread,
        peak,
        params["adoption.steepness"] / peak,
        scenario.horizon_quarters,
    )
    # Industries without jobs have nothing to average, so every job counts the same there.
    counted = np.where(jobs.sum(axis=1, keepdims=True) > 0, jobs, 1.0)
    return AiPlan(
        could_save=saving_from(central),
        saving=saving_from(usable_saving(central, data.activity_status, ai.evidence)),
        passes=cost_test(data.ai_cost_share, ai.ai_cost_scale, tax),
        adoption=adoption,
        mean_weights=counted / counted.sum(axis=1, keepdims=True),
        cost_scale=ai.ai_cost_scale,
        tax_rate=tax,
    )


def _values_at(matrix: SparseMatrix, cells: SparseMatrix) -> FloatArray:
    """`matrix` at each of the cells listed in `cells`; cells it doesn't list are zero."""
    n_cols = cells.shape[1]
    ours = matrix.rows * n_cols + matrix.cols
    order = np.argsort(ours)
    wanted = cells.rows * n_cols + cells.cols
    found = np.zeros(wanted.size)
    if ours.size:
        place = np.minimum(np.searchsorted(ours[order], wanted), ours.size - 1)
        match = ours[order][place] == wanted
        found[match] = matrix.values[order][place][match]
    return found
