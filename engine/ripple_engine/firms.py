"""What companies do with the hours AI frees and the money it saves, and what profit is left.

Dimension letters: I industries, O occupations, P adults. Money is dollars a quarter.
"""

from dataclasses import dataclass

import numpy as np

from ripple_engine.conventions import (
    MIDPOINT,
    NO_INDEX,
    SHARES_TOLERANCE,
    CompanyChoice,
    FloatArray,
    Level,
    Status,
    Unit,
)
from ripple_engine.scenario import Companies
from ripple_engine.types import (
    ArrayBundle,
    BoolArray,
    ContractError,
    IntArray,
    PersonState,
    array,
)

_FREED = (CompanyChoice.LAYOFFS, CompanyChoice.FREEZES, CompanyChoice.REDEPLOYMENT)
_SAVED = (CompanyChoice.PRICES, CompanyChoice.RAISES, CompanyChoice.INVESTMENT)


@dataclass(frozen=True, eq=False)
class CompanyPolicy(ArrayBundle):
    """Each industry's shares. `freed` splits hours into layoffs, freezes and redeployment and
    sums to 1; `saved` splits savings into prices, raises and investment; the rest is profit.
    `tax_response` is the percent fall in investment when tax cuts after-tax profit by 1%.
    """

    freed: FloatArray = array("I", len(_FREED), unit=Unit.FRACTION)
    saved: FloatArray = array("I", len(_SAVED), unit=Unit.FRACTION)
    tax_response: FloatArray = array("I", unit=Unit.FRACTION)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.allclose(self.freed.sum(axis=1), 1, rtol=0, atol=SHARES_TOLERANCE):
            raise ContractError("shares of freed hours must sum to 1")
        if (self.saved.sum(axis=1) > 1 + SHARES_TOLERANCE).any():
            raise ContractError("shares of savings can't sum to more than 1")

    @property
    def share_cut(self) -> FloatArray:
        """Share of freed hours that end jobs: layoffs plus hiring freezes, [I]."""
        cut: FloatArray = 1 - self.freed[:, CompanyChoice.REDEPLOYMENT]
        return cut


def company_policy(table: FloatArray, companies: Companies) -> CompanyPolicy:
    """The scenario's company behaviour. table: policies by industry, [I, choices, range].

    lean: halfway from each industry's own policy to all layoffs and all profit.
    grow: halfway to keeping everyone and passing every saving on in lower prices.
    freeze_hiring: its own policy, but people who leave aren't replaced instead of layoffs.
    """
    own = table[:, :, Level.CENTRAL]
    freed, saved = own[:, _FREED], own[:, _SAVED]
    # Rounded tables may miss 1 slightly.
    freed = freed / freed.sum(axis=1, keepdims=True)
    if companies.custom is not None:
        shares = companies.custom
        freed = np.tile([shares.layoffs, shares.freezes, shares.redeployment], (len(own), 1))
        saved = np.tile([shares.prices, shares.raises, shares.investment], (len(own), 1))
    elif companies.behaviour == "lean":
        freed = _halfway(freed, np.array([1.0, 0.0, 0.0]))
        saved = _halfway(saved, np.array([0.0, 0.0, 0.0]))
    elif companies.behaviour == "grow":
        freed = _halfway(freed, np.array([0.0, 0.0, 1.0]))
        saved = _halfway(saved, np.array([1.0, 0.0, 0.0]))
    elif companies.behaviour == "freeze_hiring":
        layoffs, freezes, redeployed = freed.T
        freed = np.column_stack([np.zeros_like(layoffs), layoffs + freezes, redeployed])
    return CompanyPolicy(freed, saved, own[:, CompanyChoice.TAX_RESPONSE])


def _halfway(shares: FloatArray, target: FloatArray) -> FloatArray:
    moved: FloatArray = shares + MIDPOINT * (target - shares)
    return moved


# --- hours ---


@dataclass(frozen=True, eq=False)
class HoursSplit(ArrayBundle):
    """Where freed hours go. The three parts add up to the hours freed."""

    layoff: FloatArray = array("I", "O", unit=Unit.HOURS_PER_QUARTER)
    freeze: FloatArray = array("I", "O", unit=Unit.HOURS_PER_QUARTER)
    redeploy: FloatArray = array("I", "O", unit=Unit.HOURS_PER_QUARTER)


def split_freed_hours(freed: FloatArray, shares: FloatArray, quit_hours: FloatArray) -> HoursSplit:
    """layoff = rho_L F, freeze = rho_F F, redeploy = rho_R F, hours a quarter, [I, O].

    freed: newly freed this quarter, so that no job is cut twice. shares: rho, [I, 3].
    quit_hours: hours of people who leave anyway.
    Rule: a hiring freeze can only use jobs people leave, so any excess becomes layoffs.
    """
    if not np.allclose(shares.sum(axis=1), 1, rtol=0, atol=SHARES_TOLERANCE):
        raise ValueError("shares of freed hours must sum to 1")
    layoffs, freezes, redeployed = (freed * shares[:, [i]] for i in range(shares.shape[1]))
    possible = np.minimum(freezes, quit_hours)
    return HoursSplit(layoffs + (freezes - possible), possible, redeployed)


def positions(hours: FloatArray, usual_hours: FloatArray) -> FloatArray:
    """Jobs = hours / usual hours per worker, [I, O]."""
    jobs: FloatArray = hours / usual_hours
    return jobs


def choose_people(
    cell: IntArray, target: FloatArray, weights: FloatArray, order: FloatArray, last: FloatArray
) -> BoolArray:
    """Take people in random order until each cell's target weight is reached, [P].

    cell: which target each person counts towards, or -1 for nobody. order, last: random
    numbers from 0 to 1 per person. The person who would overshoot is taken with a chance equal
    to what is still needed over their weight, so the expected weight equals the target (or
    everyone, if the target is larger). Invariants: nobody outside a cell is taken, and a higher
    target never takes fewer people.
    """
    chosen = np.zeros(cell.size, dtype=np.bool_)
    # Nobody is taken from a cell that needs nobody, and sorting is slow, so leave those out.
    people = np.flatnonzero((cell >= 0) & (target[cell] > 0))
    if people.size == 0:
        return chosen
    people = people[np.lexsort((order[people], cell[people]))]
    cells, weight = cell[people], weights[people]
    before = np.cumsum(weight) - weight
    starts = np.flatnonzero(np.diff(cells, prepend=cells[0] - 1))
    before -= np.repeat(before[starts], np.diff(starts, append=cells.size))
    still_needed = target[cells] - before
    chosen[people] = last[people] * weight < still_needed
    return chosen


def select_layoffs(
    target: FloatArray, persons: PersonState, weights: FloatArray, draws: FloatArray
) -> BoolArray:
    """Who loses their job, picked at random within each state, industry and occupation, [P].

    target: workers to lay off, [I, O], shared among states in proportion to the people who
    work there now. draws: [2, P]. The expected number laid off equals the target.
    """
    working = np.flatnonzero(persons.status == Status.EMPLOYED)
    job = persons.industry[working] * target.shape[1] + persons.occupation[working]
    place = job + target.size * persons.state[working]
    places, inside = np.unique(place, return_inverse=True)
    staff = np.bincount(inside, weights=weights[working])
    by_job = np.bincount(job, weights=weights[working], minlength=target.size)
    share = np.minimum(target.ravel() / np.where(by_job > 0, by_job, 1), 1)
    cell = np.full(weights.size, NO_INDEX)
    cell[working] = inside
    return choose_people(cell, staff * share[places % target.size], weights, draws[0], draws[1])


# --- money ---


def savings(
    freed: FloatArray, hourly_wage: FloatArray, ai_cost_share: FloatArray, cost_scale: float
) -> FloatArray:
    """S_i = sum_o F_io w_io [(rho_L + rho_F) + rho_R - phi_o x scale], dollars, [I].

    The shares of freed hours add up to 1, so only the cost of AI is taken off. freed: all the
    hours AI does this quarter. cost_scale: include any AI tax, which companies also pay.
    """
    saved: FloatArray = (freed * hourly_wage * (1 - ai_cost_share * cost_scale)).sum(axis=1)
    return saved


@dataclass(frozen=True, eq=False)
class Decisions(ArrayBundle):
    """How companies use their savings."""

    unit_cost_change: FloatArray = array("I", unit=Unit.FRACTION)
    raises: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    investment: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)


def savings_decisions(saved: FloatArray, shares: FloatArray, output_value: FloatArray) -> Decisions:
    """dv = -pi_P S / output, raises = pi_W S, investment = pi_I S.

    saved: S, [I]. shares: pi, [I, 3]. output_value: base-year dollars a quarter, [I].
    dv is the cut in cost per dollar of output since the base year that buyers get.
    """
    if (shares.sum(axis=1) > 1 + SHARES_TOLERANCE).any():
        raise ValueError("shares of savings can't sum to more than 1")
    prices, raises, investment = (saved * shares[:, i] for i in range(shares.shape[1]))
    return Decisions(-prices / output_value, raises, investment)


def profits(
    revenue: FloatArray,
    intermediate: FloatArray,
    wages: FloatArray,
    ai_cost: FloatArray,
    production_taxes: FloatArray,
) -> FloatArray:
    """Profit = revenue - inputs - wages - AI - taxes on production, before corporate tax, [I].

    intermediate excludes AI. ai_cost includes any AI tax. production_taxes are net of
    subsidies.
    """
    left: FloatArray = revenue - intermediate - wages - ai_cost - production_taxes
    return left


def payouts(after_tax: FloatArray, payout_rate: FloatArray) -> tuple[FloatArray, FloatArray]:
    """(paid, retained): paid = rate x last quarter's after-tax profit, [I].

    Rule: an industry that made a loss pays nothing, and the loss stays with it.
    """
    paid: FloatArray = payout_rate * np.maximum(after_tax, 0)
    return paid, after_tax - paid
