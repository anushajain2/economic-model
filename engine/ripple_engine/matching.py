"""The job market: who leaves, where people look, who is hired, and what others decide.

Dimension letters: P adults, S states, I industries, O occupations, N possible moves between
occupations. Pay is dollars a quarter.
"""

from dataclasses import dataclass, fields, replace

import numpy as np

from ripple_engine.conventions import MIDPOINT, NO_INDEX, FloatArray, Status
from ripple_engine.firms import choose_people
from ripple_engine.types import BoolArray, IntArray, PersonState, SparseMatrix

_BISECTIONS = np.finfo(np.float64).nmant


# --- leaving and opening jobs ---


def normal_churn(
    persons: PersonState, weights: FloatArray, leave_rate: FloatArray, draws: FloatArray
) -> BoolArray:
    """Who leaves work for ordinary reasons this quarter and looks for another job, [P].

    Each industry loses its normal share of workers, picked at random. draws: [2, P], the same
    in every scenario, so mostly the same people leave. leave_rate: per quarter, [I].
    """
    cell = np.where(persons.status == Status.EMPLOYED, persons.industry, NO_INDEX)
    working = cell >= 0
    staff = np.bincount(cell[working], weights=weights[working], minlength=leave_rate.size)
    return choose_people(cell, staff * leave_rate, weights, draws[0], draws[1])


def openings_by_cell(openings: FloatArray, emp_state: FloatArray) -> FloatArray:
    """V_so = sum_i V_io x state s's share of industry i's jobs, [S, O].

    openings: national, by industry and occupation, [I, O]. emp_state: base-year jobs, [S, I].
    """
    return state_shares(emp_state) @ openings


def state_shares(emp_state: FloatArray) -> FloatArray:
    """Each state's share of every industry's jobs, [S, I]. An industry without jobs has none."""
    total = emp_state.sum(axis=0)
    return np.divide(emp_state, total, out=np.zeros_like(emp_state), where=total > 0)


def new_work_openings(
    ai_layoffs: float, per_layoff: float, emp: FloatArray, saving: FloatArray
) -> FloatArray:
    """nu x AI layoffs, shared in proportion to emp_o x H_o x (1 - H_o), [O]. saving: H.

    New kinds of work appear where AI does part of a job rather than most or none of it.
    Invariant: adds up to nu x AI layoffs, unless no occupation is partly exposed.
    """
    weight = emp * saving * (1 - saving)
    total = float(weight.sum())
    if total <= 0:
        return np.zeros_like(emp)
    shared: FloatArray = ai_layoffs * per_layoff * weight / total
    return shared


# --- searching ---


@dataclass(frozen=True, eq=False)
class SearchNetwork:
    """Occupations people move between, sorted by origin.

    weight: chance of each move in normal times, [groups, N], for the groups of `Searcher`.
    first, last: each origin's range of entries, [O].
    """

    origin: IntArray
    target: IntArray
    weight: FloatArray
    first: IntArray
    last: IntArray


def search_network(transitions: SparseMatrix, retrain_neighbours: SparseMatrix) -> SearchNetwork:
    """Combine measured moves with those that retraining opens up.

    Each origin's weights sum to 1. Retrained people weigh measured moves and new ones equally.
    """
    size = transitions.shape[0]
    codes = [matrix.rows * size + matrix.cols for matrix in (transitions, retrain_neighbours)]
    cells = np.union1d(np.union1d(*codes), np.arange(size) * (size + 1))
    origin, target = cells // size, cells % size

    def spread(matrix: SparseMatrix, code: IntArray) -> FloatArray:
        values = np.zeros(cells.size)
        values[np.searchsorted(cells, code)] = matrix.values
        return _shares(values, origin, size)

    usual = spread(transitions, codes[0])
    trained = _shares(usual + spread(retrain_neighbours, codes[1]), origin, size)
    everyone = np.arange(size)
    return SearchNetwork(
        origin,
        target,
        np.array([usual, trained, (origin == target).astype(np.float64)]),
        np.searchsorted(origin, everyone),
        np.searchsorted(origin, everyone, side="right"),
    )


def _shares(values: FloatArray, group: IntArray, n_groups: int) -> FloatArray:
    """Each value over its group's total; all zero in a group that adds up to zero."""
    total = np.bincount(group, weights=values, minlength=n_groups)[group]
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def search_shares(network: SearchNetwork, openings: FloatArray) -> FloatArray:
    """pi = T_oo' V_so' / sum_o'' T_oo'' V_so'', [S, groups, N].

    Where each job-seeker looks, by state, `Searcher` group and origin. openings: V, [S, O].
    Invariant: shares sum to 1 for each origin, or 0 where nothing suitable is open.
    """
    pull: FloatArray = network.weight[None, :, :] * openings[:, None, network.target]
    running = np.concatenate([np.zeros((*pull.shape[:-1], 1)), pull.cumsum(axis=-1)], axis=-1)
    total = running[:, :, network.last] - running[:, :, network.first]
    by_move = total[:, :, network.origin]
    shares: FloatArray = np.divide(pull, by_move, out=np.zeros_like(pull), where=by_move > 0)
    return shares


def effective_seekers(
    network: SearchNetwork, shares: FloatArray, seekers: FloatArray
) -> FloatArray:
    """U_so' = sum_o seekers_so x pi_oo', [S, O]. seekers: by state, group and
    origin, [S, groups, O]."""
    looking = (seekers[:, :, network.origin] * shares).sum(axis=1)
    found = np.zeros((seekers.shape[0], seekers.shape[-1]))
    np.add.at(found.T, network.target, looking.T)
    return found


def choose_target(
    network: SearchNetwork,
    shares: FloatArray,
    state: IntArray,
    group: IntArray,
    origin: IntArray,
    draws: FloatArray,
) -> IntArray:
    """The occupation each job-seeker applies to, with chances pi, or -1 if nothing is open."""
    running = np.cumsum(shares, axis=-1)
    flat = running + np.arange(running[:, :, 0].size).reshape((*running.shape[:-1], 1)) * (
        network.first.size + 1
    )
    moves = network.origin.size
    row = state * shares.shape[1] + group
    start, end = network.first[origin], network.last[origin]
    before = np.where(start > 0, running[state, group, np.maximum(start - 1, 0)], 0.0)
    has_moves = end > start
    total = np.where(has_moves, running[state, group, np.maximum(end - 1, 0)], before) - before
    wanted = row * (network.first.size + 1) + before + draws * total
    place = np.searchsorted(flat.ravel(), wanted, side="right") - row * moves
    place = np.clip(place, start, np.maximum(end - 1, 0))
    open_somewhere = total > MIDPOINT  # totals are 1 or 0, apart from rounding
    target: IntArray = np.where(open_somewhere, network.target[place], NO_INDEX)
    return target


# --- hiring ---


def hires(seekers: FloatArray, openings: FloatArray, mu: float, alpha: float) -> FloatArray:
    """M = min(mu U^alpha V^(1-alpha), U, V), offers made in each market, [S, O]."""
    matched = mu * seekers**alpha * openings ** (1 - alpha)
    result: FloatArray = np.minimum(np.minimum(matched, seekers), openings)
    return result


def offered_pay(
    persons: PersonState,
    target: IntArray,
    wage: FloatArray,
    quarters_out: IntArray,
    pay_drop: FloatArray,
    usual_drop: float,
) -> FloatArray:
    """Old pay x local wage there / local wage in the old occupation x (1 - drop) / usual, [P].

    People keep their standing relative to the local wage, so skilled workers are offered
    more. pay_drop: measured fall in pay by quarters out of work. usual_drop: the average of
    1 - drop over normal hiring, which local wages already include. Someone with no past pay
    is offered the local wage.
    """
    there = wage[persons.state, target]
    here = wage[persons.state, np.maximum(persons.occupation, 0)]
    standing = np.where((persons.wage > 0) & (persons.occupation >= 0), persons.wage / here, 1.0)
    late = np.minimum(quarters_out, pay_drop.size - 1)
    offer: FloatArray = there * standing * (1 - pay_drop[late]) / usual_drop
    return np.where(target >= 0, offer, 0.0)


def accept(
    offer: FloatArray, old_pay: FloatArray, reservation: FloatArray, current_pay: FloatArray
) -> BoolArray:
    """Whether an offer is at least reservation x old pay, and beats any gig work, [P]."""
    taken: BoolArray = (offer >= reservation * old_pay) & (offer >= current_pay)
    return taken


def steady_matching(
    seekers: FloatArray,
    openings: FloatArray,
    accepting: FloatArray,
    needed: float,
    alpha: float,
) -> float:
    """The mu at which people are expected to take `needed` jobs this quarter.

    Used when nothing changes, so that employment stays at its base-year level; the same mu then
    applies to every scenario. accepting: share of offers taken in each market, [S, O]. If even
    filling every opening isn't enough, the mu that fills them all.
    """

    def taken(mu: float) -> float:
        return float((hires(seekers, openings, mu, alpha) * accepting).sum())

    busy = (seekers > 0) & (openings > 0)
    if not busy.any():
        return 0.0
    possible = np.minimum(seekers, openings)[busy]
    high = float((possible / (seekers[busy] ** alpha * openings[busy] ** (1 - alpha))).max())
    low = 0.0
    if taken(high) <= needed:
        return high
    for _ in range(_BISECTIONS):
        middle = MIDPOINT * (low + high)
        low, high = (middle, high) if taken(middle) < needed else (low, middle)
    return high


def acceptance_rates(
    persons: PersonState,
    people: IntArray,
    looking: FloatArray,
    group: IntArray,
    network: SearchNetwork,
    shares: FloatArray,
    wage: FloatArray,
    reservation: FloatArray,
    current_pay: FloatArray,
    pay_drop: FloatArray,
    usual_drop: float,
) -> FloatArray:
    """Share of offers that would be accepted in each market, [S, O].

    people: job-seekers' records. The other person arrays are [P]. Goes through every move each
    of them could make.
    """
    origin = persons.occupation[people]
    moves = network.last[origin] - network.first[origin]
    who = np.repeat(people, moves)
    starts = np.cumsum(moves) - moves
    move = np.arange(who.size) - np.repeat(starts, moves) + np.repeat(network.first[origin], moves)
    target, state = network.target[move], persons.state[who]
    repeated = PersonState(
        **{item.name: getattr(persons, item.name)[who] for item in fields(persons)}
    )
    offer = offered_pay(repeated, target, wage, persons.quarters_out[who], pay_drop, usual_drop)
    takes = accept(offer, persons.wage[who], reservation[who], current_pay[who])
    flow = looking[who] * shares[state, group[who], move]
    applied, taken = np.zeros_like(wage), np.zeros_like(wage)
    np.add.at(applied, (state, target), flow)
    np.add.at(taken, (state, target), flow * takes)
    return np.divide(taken, applied, out=np.zeros_like(taken), where=applied > 0)


def takes_gig(reservation: FloatArray, gig_pay_ratio: float) -> BoolArray:
    """Whether someone would rather do gig work, always available, than keep waiting, [P]."""
    takes: BoolArray = reservation < gig_pay_ratio
    return takes


def pick_industry(
    openings: FloatArray, shares: FloatArray, state: IntArray, target: IntArray, draws: FloatArray
) -> IntArray:
    """The industry each new hire joins, in proportion to its openings there, [hires].

    openings: national, [I, O]. shares: each state's share of every industry, [S, I].
    """
    running = (openings[:, target] * shares[state].T).cumsum(axis=0)
    passed: IntArray = (running <= draws * running[-1]).sum(axis=0)
    chosen: IntArray = np.minimum(passed, running.shape[0] - 1)
    return chosen


# --- other choices ---


@dataclass(frozen=True, eq=False)
class Chances:
    """Each adult's chance of each choice this quarter, from household policies, [P]."""

    retrain: FloatArray
    move: FloatArray
    stop_search: FloatArray
    early_claim: FloatArray
    partner_more_hours: FloatArray
    partner_start_search: FloatArray


@dataclass(frozen=True, eq=False)
class Choices:
    """Who does what this quarter, [P]. Nobody does more than one thing."""

    claims: BoolArray
    retrains: BoolArray
    moves: BoolArray
    stops: BoolArray
    more_hours: BoolArray
    starts: BoolArray


def household_choices(
    persons: PersonState,
    waiting: BoolArray,
    partner: BoolArray,
    chances: Chances,
    age: IntArray,
    pension_age: int,
    free_to_move: BoolArray,
    full_hours: FloatArray,
    normal_entry: float,
    draws: FloatArray,
) -> Choices:
    """What people still out of work, and their partners, decide after a quarter's search.

    waiting: searched this quarter without success. partner: lives with someone out of work.
    Tried in order: claim Social Security early (only from `pension_age`), retrain (only where
    jobs nearby are scarcer than usual), move (only if nobody at home has a job), stop
    searching. normal_entry: chance that someone outside the workforce starts looking in normal
    times, which balances those who stop. draws: [4, P].
    """
    first, second, third, fourth = draws
    claims = waiting & (age >= pension_age) & (first < chances.early_claim)
    left = waiting & ~claims
    retrains = left & persons.can_retrain & (second < chances.retrain)
    left = left & ~retrains
    moves = left & free_to_move & (third < chances.move)
    left = left & ~moves
    stops = left & (fourth < chances.stop_search)

    part_time = (persons.status == Status.EMPLOYED) & (persons.hours < full_hours)
    more_hours = partner & part_time & (first < chances.partner_more_hours)
    outside = (persons.status == Status.OUT_OF_WORKFORCE) & (persons.occupation >= 0)
    chance = normal_entry + np.where(partner, chances.partner_start_search, 0.0)
    starts = outside & (second < chance)
    return Choices(claims, retrains, moves, stops, more_hours, starts)


def entry_chance(
    persons: PersonState, choices: Choices, weights: FloatArray, base_status: IntArray
) -> float:
    """Chance of starting to look for work that keeps the workforce at its base-year size.

    (base-year workforce - workforce after this quarter's choices) / people who could start.
    choices: what people decide when nobody but partners of the unemployed starts looking.
    Used when nothing changes; the same chance then applies to every scenario.
    """
    active = (Status.EMPLOYED, Status.GIG_PART_TIME, Status.UNEMPLOYED, Status.RETRAINING)
    before = float(weights[np.isin(base_status, active)].sum())
    now = (np.isin(persons.status, active) | choices.starts) & ~(choices.claims | choices.stops)
    outside = (persons.status == Status.OUT_OF_WORKFORCE) & (persons.occupation >= 0)
    pool = float(weights[outside].sum())
    missing = before - float(weights[now].sum())
    return min(max(missing, 0.0) / pool, 1.0) if pool > 0 else 0.0


def choose_state(
    home: IntArray,
    occupation: IntArray,
    openings: FloatArray,
    wage: FloatArray,
    price_level: FloatArray,
    draws: FloatArray,
) -> IntArray:
    """Where movers go: in proportion to openings x pay / prices there, [movers].

    openings, wage: by state and occupation. price_level: by state. Someone whose occupation
    has no openings anywhere else stays put.
    """
    appeal = openings[:, occupation] * wage[:, occupation] / price_level[:, None]
    appeal[home, np.arange(home.size)] = 0.0
    running = appeal.cumsum(axis=0)
    chosen = (running <= draws * running[-1]).sum(axis=0)
    destination: IntArray = np.where(running[-1] > 0, np.minimum(chosen, len(running) - 1), home)
    return destination


def apply_choices(
    persons: PersonState,
    choices: Choices,
    destination: IntArray,
    pension: FloatArray,
    retraining_quarters: int,
    full_hours: FloatArray,
) -> PersonState:
    """New statuses after `household_choices`. destination: state after any move, [P]."""
    status = persons.status.copy()
    status[choices.claims] = Status.RETIRED
    status[choices.retrains] = Status.RETRAINING
    status[choices.stops] = Status.OUT_OF_WORKFORCE
    status[choices.starts] = Status.UNEMPLOYED
    longer = np.where(choices.more_hours, full_hours, persons.hours)
    ratio = np.where(choices.more_hours, longer / np.where(choices.more_hours, persons.hours, 1), 1)
    return replace(
        persons,
        status=status,
        state=destination,
        pension=np.where(choices.claims, pension, persons.pension),
        retraining_left=np.where(choices.retrains, retraining_quarters, persons.retraining_left),
        quarters_out=np.where(choices.starts, 0, persons.quarters_out),
        hours=longer,
        wage=persons.wage * ratio,
        pay_before=persons.pay_before * ratio,
        longer_hours=persons.longer_hours | choices.more_hours,
    )
