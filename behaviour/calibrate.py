"""Nudge reasoned behaviour toward what surveys show, as little as possible."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from ripple_engine.conventions import (
    AGE_BANDS,
    CUSHION_BANDS,
    ENGINE_VERSION,
    FLEXIBLE_GROUPS,
    SPELL_QUARTERS,
    FloatArray,
    HouseholdKind,
    Situation,
    Status,
    TypeKey,
)
from ripple_engine.measures import Population
from ripple_engine.params import Params
from ripple_engine.run import simulate_quarters
from ripple_engine.scenario import Scenario, baseline_of
from ripple_engine.setup import prepare
from ripple_engine.types import IntArray, PolicyArrays, Snapshot, SnapshotVersions

from behaviour.actions import DEEPEST_CUT
from behaviour.moments import MARGIN, SPELLS, Moments, age_band, shares, spell_band
from behaviour.types import members

LARGEST_SHIFT = 1.0  # on the log-odds scale, and for the log of a factor
REVIEW_SHIFT = 0.5  # a larger shift means the reasoning needs a second look
ROUNDS = 12
ENOUGH_CLOSE = 0.9  # of the cells of the held-out year
REPLAY_QUARTERS = 12
STEP = 0.7  # of each gap closed at a time: cells affect each other through the job market
_EDGE = 1e-4  # keeps log-odds finite
_JOB_LOSS = [Situation.MAIN_EARNER_LAID_OFF, Situation.SECOND_EARNER_LAID_OFF]


def log_odds(share: FloatArray) -> FloatArray:
    inside = np.clip(share, _EDGE, 1 - _EDGE)
    found: FloatArray = np.log(inside / (1 - inside))
    return found


def from_log_odds(value: FloatArray) -> FloatArray:
    found: FloatArray = 1 / (1 + np.exp(-value))
    return found


def needed_shift(simulated: FloatArray, target: FloatArray) -> FloatArray:
    """Log-odds shift that turns one share into the other: logit(target) - logit(simulated)."""
    return log_odds(target) - log_odds(simulated)


@dataclass(frozen=True, eq=False)
class Shifts:
    """finding: shift in the log-odds of finding work, [kinds, ages, spells]. leaving: the same
    for giving up, [ages, spells]. cutting: log of the factor on spending cuts, [cushions]."""

    finding: FloatArray
    leaving: FloatArray
    cutting: FloatArray

    def capped(self) -> "Shifts":
        return Shifts(*(np.clip(one, -LARGEST_SHIFT, LARGEST_SHIFT) for one in self.parts()))

    def parts(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        return self.finding, self.leaving, self.cutting


def no_shifts() -> Shifts:
    ages, spells = len(AGE_BANDS) + 1, len(SPELLS) + 1
    return Shifts(
        np.zeros((len(HouseholdKind), ages, spells)),
        np.zeros((ages, spells)),
        np.zeros(len(CUSHION_BANDS) + 1),
    )


def gaps(simulated: Moments, measured: Moments, seekers: FloatArray) -> Shifts:
    """What is still missing in each cell; 0 where nothing was measured or simulated.

    The overall rate of finding work comes from openings, not from how people behave, so
    behaviour only has to explain who finds work sooner: the average gap, weighted by
    `seekers`, [kinds, ages, spells], is taken out.
    """
    finding = needed_shift(simulated.finding, measured.finding)
    known = ~np.isnan(finding)
    weight = np.where(known, seekers, 0.0)
    if weight.sum() > 0:
        finding = finding - (weight * np.nan_to_num(finding)).sum() / weight.sum()
    low = np.clip(simulated.spending_cut, _EDGE, None)
    cutting = np.log(np.clip(measured.spending_cut, _EDGE, None) / low)
    return Shifts(
        np.nan_to_num(finding),
        np.nan_to_num(needed_shift(simulated.leaving, measured.leaving)),
        np.nan_to_num(cutting),
    )


def within_margin(simulated: Moments, measured: Moments, missing: Shifts) -> Shifts:
    """1 where a simulated share is as close as the survey can tell, or can't be compared."""

    def close(share: FloatArray, margin: FloatArray, left: FloatArray) -> FloatArray:
        aimed = from_log_odds(log_odds(share) - left)  # the simulated share, level taken out
        unknown = np.isnan(share) | (left == 0)
        return np.where(unknown | (np.abs(aimed - share) <= margin), 1.0, 0.0)

    cut_gap = np.abs(simulated.spending_cut - measured.spending_cut)
    return Shifts(
        close(measured.finding, measured.finding_margin, missing.finding),
        close(measured.leaving, measured.leaving_margin, missing.leaving),
        np.where(np.isnan(cut_gap) | (cut_gap <= measured.spending_margin), 1.0, 0.0),
    )


def apply(policies: PolicyArrays, shifts: Shifts, mix: FloatArray) -> PolicyArrays:
    """Shift every type by the average of its households' cells.

    Someone who finds work sooner accepts lower pay, so the lowest pay accepted moves the other
    way. mix: share of each type's households by kind and age, [B, kinds, ages].
    """
    band = spell_band(np.arange(SPELL_QUARTERS))
    finding = np.tensordot(mix, shifts.finding, axes=2)[:, band]
    leaving = np.tensordot(mix.sum(axis=1), shifts.leaving, axes=1)[:, band]
    factor = np.exp(shifts.cutting)[policies.type_keys[:, TypeKey.CUSHION]]

    reservation = policies.reservation.copy()
    stop, cut = policies.stop_search.copy(), policies.cut_share.copy()
    for situation in _JOB_LOSS:
        path = reservation[:, situation]
        moved = from_log_odds(log_odds(path) - finding[:, :, None])
        moved = np.where(finding[:, :, None] == 0, path, moved)
        reservation[:, situation] = np.minimum.accumulate(moved, axis=1)
        chance = stop[:, situation]
        shifted = from_log_odds(log_odds(chance) + leaving[:, :, None])
        stop[:, situation] = np.where(leaving[:, :, None] == 0, chance, shifted)
        scaled = cut[:, situation] * factor[:, None, None, None]
        cut[:, situation] = np.minimum(scaled, np.maximum(cut[:, situation], DEEPEST_CUT))
    return replace(policies, reservation=reservation, stop_search=stop, cut_share=cut)


def cell_mix(keys: IntArray, households: IntArray, weight: FloatArray) -> FloatArray:
    """Share of each type's households by kind and age, [B, kinds, ages].

    Savings are ignored, because any household can end up in any savings band.
    """
    found = np.zeros((len(keys), len(HouseholdKind), len(AGE_BANDS) + 1))
    for row, key in enumerate(keys):
        anyone = key.copy()
        anyone[TypeKey.CUSHION] = -1
        here = members(anyone, households)
        cells = (households[here, TypeKey.KIND], households[here, TypeKey.AGE])
        np.add.at(found[row], cells, weight[here])
    total = found.sum(axis=(1, 2), keepdims=True)
    return np.divide(found, total, out=np.zeros_like(found), where=total > 0)


@dataclass(frozen=True, eq=False)
class Calibration:
    policies: PolicyArrays
    shifts: Shifts
    within: Shifts  # 1 where the survey can't tell the result from the real thing
    rounds: int

    @property
    def converged(self) -> bool:
        return all(bool(one.all()) for one in self.within.parts())

    @property
    def to_review(self) -> list[str]:
        """Cells whose reasoning was far from what people did."""
        found = []
        for name, values in vars(self.shifts).items():
            for cell in np.argwhere(np.abs(values) > REVIEW_SHIFT):
                place = tuple(cell.tolist())
                found.append(f"{name} {place}: {values[place]:+.2f}")
        return found


@dataclass(frozen=True)
class HeldOut:
    """How well the calibrated model foresees a year it has never seen."""

    cells: int
    close: float  # share of cells within two sampling errors, for finding work
    in_order: bool  # more savings never means deeper cuts, in the model

    @property
    def passed(self) -> bool:
        return self.cells > 0 and self.close >= ENOUGH_CLOSE and self.in_order


def held_out_check(simulated: Moments, seen: Moments) -> HeldOut:
    gap = np.abs(simulated.finding - seen.finding)
    known = ~np.isnan(gap)
    close = gap[known] <= 2 * seen.finding_margin[known] / MARGIN
    cuts = simulated.spending_cut[~np.isnan(simulated.spending_cut)]
    return HeldOut(
        int(known.sum()),
        float(close.mean()) if close.size else 0.0,
        bool((np.diff(cuts) <= 0).all()),
    )


def quiet_scenario(versions: SnapshotVersions, quarters: int = REPLAY_QUARTERS) -> Scenario:
    """The base economy with nothing happening to it."""
    return Scenario.model_validate(
        {
            "scenario": "quiet",
            "label": "Nothing changes",
            "version": versions.model_dump() | {"engine": ENGINE_VERSION},
            "start": "2027Q1",
            "horizon_quarters": quarters,
            "ai": {
                "evidence": "tested_and_reasoned",
                "spread": 0.0,
                "years_to_peak": 5,
                "ai_cost_scale": 1.0,
            },
            "companies": {"behaviour": "reasoned_default"},
            "new_work_per_job_automated": 0.0,
            "policy": {},
            "uncertainty": {"runs": 1, "seed": 1},
        }
    )


Replay = Callable[[PolicyArrays], tuple[Moments, FloatArray]]


def calibrate(
    policies: PolicyArrays, measured: Moments, replay: Replay, mix: FloatArray
) -> Calibration:
    """Shift, run the base economy again and compare, until every cell is within its margin.

    replay: simulated moments, and job-seekers by cell. Shifts are always made to the original
    answers and never exceed 1.
    """
    shifts = no_shifts()
    for done in range(ROUNDS + 1):
        now = apply(policies, shifts, mix)
        simulated, seekers = replay(now)
        missing = gaps(simulated, measured, seekers)
        within = within_margin(simulated, measured, missing)
        result = Calibration(now, shifts, within, done)
        if result.converged or done == ROUNDS:
            break
        shifts = Shifts(
            *(
                old + STEP * gap * (1 - fine)
                for old, gap, fine in zip(
                    shifts.parts(), missing.parts(), within.parts(), strict=True
                )
            )
        ).capped()
    return result


def _spending(population: Population, group: IntArray, band: IntArray) -> FloatArray:
    """Flexible spending by cushion of households whose earner has just lost a job, last quarter
    and now, and then of households with everyone still in work, [4, cushions]."""
    before, now = population.before.households, population.now.households
    out = now.situations[:, _JOB_LOSS]
    was_out = (before.situations[:, _JOB_LOSS] > 0).any(axis=1)
    hit = (out == 1).any(axis=1) & ~was_out
    fine = (out == 0).all(axis=1) & ~was_out
    flexible = group < FLEXIBLE_GROUPS
    bands = len(CUSHION_BANDS) + 1
    return np.array(
        [
            np.bincount(
                band[who],
                weights=population.weights[who] * one.spending[who][:, flexible].sum(axis=1),
                minlength=bands,
            )
            for who in (hit, fine)
            for one in (before, now)
        ]
    )


def _fall(spent: FloatArray) -> FloatArray:
    """1 - (change among those hit) / (change among the others), NaN where nobody was hit."""
    hit_before, hit_now, before, now = spent
    known = (hit_before > 0) & (before > 0) & (now > 0)
    unknown = np.full(len(now), np.nan)
    change = np.divide(hit_now * before, hit_before * now, out=unknown, where=known)
    found: FloatArray = 1 - change
    return found


def replay_of(snapshot: Snapshot, scenario: Scenario, params: Params, seed: int) -> Replay:
    """The base economy without any change, run with whatever policies are given.

    The same random numbers are used every time, so differences come from the policies.
    """
    data = snapshot.households
    home, group = data.p_household, snapshot.bridge.category_group
    base = baseline_of(scenario)

    def replay(policies: PolicyArrays) -> tuple[Moments, FloatArray]:
        setup = prepare(replace(snapshot, policies=policies), base, params)
        cells: list[FloatArray] = []
        spent = np.zeros((4, len(CUSHION_BANDS) + 1))  # hit before and after, others the same
        for population, outputs in simulate_quarters(setup, seed, None):
            before, now = population.before, population.now
            looking = before.persons.status == Status.UNEMPLOYED
            status = now.persons.status[looking]
            people = home[looking]
            age = data.p_age[looking] + before.quarter // 4
            cells.append(
                np.array(
                    [
                        data.hh_kind[people],
                        age_band(age),
                        spell_band(before.persons.quarters_out[looking]),
                        (status == Status.EMPLOYED) | (status == Status.GIG_PART_TIME),
                        (status == Status.OUT_OF_WORKFORCE) | (status == Status.RETIRED),
                        data.hh_weight[people],
                    ],
                    dtype=np.float64,
                )
            )
            row = outputs.household_plan.row
            spent += _spending(population, group, policies.type_keys[row, TypeKey.CUSHION])
        kind, ages, spell, found, left, weight = np.concatenate(cells, axis=1)
        place = (kind.astype(np.int64), ages.astype(np.int64), spell.astype(np.int64))
        empty = no_shifts()
        finding, _ = shares(place, found, weight, empty.finding.shape)
        leaving, _ = shares(place[1:], left, weight, empty.leaving.shape)
        seekers = np.zeros(empty.finding.shape)
        np.add.at(seekers, place, weight)
        return (
            Moments(finding, leaving, _fall(spent), empty.finding, empty.leaving, empty.cutting),
            seekers,
        )

    return replay
