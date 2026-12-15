"""Behaviour moves toward the surveys, by as little as it takes and never too far."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from ripple_engine.conventions import CUSHION_BANDS, CategoryGroup, Situation, TypeKey
from ripple_engine.households import committed_total, cushion_months
from ripple_engine.measures import Population
from ripple_engine.params import build_params
from ripple_engine.setup import prepare
from ripple_engine.types import PolicyArrays, SnapshotVersions

from behaviour import calibrate as cal
from behaviour.moments import Moments
from tests.fixtures.toy.policies import toy_policies
from tests.fixtures.toy.snapshot import TOY_REGISTRY, VERSIONS, toy_snapshot

JOB = Situation.MAIN_EARNER_LAID_OFF
SHAPE = cal.no_shifts()
MIX = np.full((4, 5, 4), 1 / 20)


def moments(finding: float, leaving: float, cut: object, margin: float = 0.005) -> Moments:
    return Moments(
        np.full(SHAPE.finding.shape, finding), np.full(SHAPE.leaving.shape, leaving),
        np.broadcast_to(np.array(cut, dtype=float), 4).copy(),
        np.full(SHAPE.finding.shape, margin), np.full(SHAPE.leaving.shape, margin),
        np.full(4, margin),
    )  # fmt: skip


def test_the_shift_between_two_shares() -> None:
    assert cal.needed_shift(np.array(0.2), np.array(0.3)) == pytest.approx(0.538997, abs=1e-6)
    shares = np.array([0.1, 0.5, 0.9])
    np.testing.assert_allclose(cal.from_log_odds(cal.log_odds(shares)), shares)
    assert np.isfinite(cal.log_odds(np.array([0.0, 1.0]))).all()


def test_no_shift_changes_nothing() -> None:
    raw = toy_policies()
    same = cal.apply(raw, cal.no_shifts(), MIX)
    for name in ("reservation", "stop_search", "cut_share"):
        np.testing.assert_allclose(getattr(same, name), getattr(raw, name))


def test_each_shift_moves_its_own_choice_the_right_way() -> None:
    raw, none = toy_policies(), cal.no_shifts()
    sooner = cal.apply(raw, replace(none, finding=none.finding + 0.5), MIX)
    assert (sooner.reservation[:, JOB] < raw.reservation[:, JOB]).all()
    assert (np.diff(sooner.reservation, axis=2) <= 1e-12).all()
    other = Situation.PRICES_FALL
    np.testing.assert_array_equal(sooner.reservation[:, other], raw.reservation[:, other])

    late = none.leaving.copy()
    late[:, 3] = 0.539  # out of work for a year or more
    giving_up = cal.apply(raw, replace(none, leaving=late), MIX)
    np.testing.assert_allclose(giving_up.stop_search[:, JOB, :4], raw.stop_search[:, JOB, :4])
    odds = cal.log_odds(giving_up.stop_search[0, JOB, 4:]) - cal.log_odds(
        raw.stop_search[0, JOB, 4:]
    )
    np.testing.assert_allclose(odds, 0.539)

    deeper = cal.apply(raw, replace(none, cutting=np.array([0, np.log(1.5), 0, 0])), MIX)
    np.testing.assert_allclose(deeper.cut_share[1, JOB], raw.cut_share[1, JOB] * 1.5)
    np.testing.assert_allclose(deeper.cut_share[0], raw.cut_share[0])
    most = cal.apply(raw, replace(none, cutting=np.full(4, 1.0)), MIX)
    assert most.cut_share.max() == pytest.approx(0.95)


def test_types_shift_by_the_average_of_their_households() -> None:
    raw, none = toy_policies(), cal.no_shifts()
    finding = none.finding.copy()
    finding[1] = 0.8
    mix = np.zeros((4, 5, 4))
    mix[0, 1, 0] = 1
    mix[1, 1, 2] = mix[1, 0, 2] = 0.5
    mix[2:, 0, 0] = 1
    found = cal.apply(raw, replace(none, finding=finding), mix)
    gap = cal.log_odds(raw.reservation[:, JOB]) - cal.log_odds(found.reservation[:, JOB])
    np.testing.assert_allclose(gap[0], 0.8)
    np.testing.assert_allclose(gap[1], 0.4)
    np.testing.assert_allclose(gap[2:], 0)


def test_mix_ignores_savings() -> None:
    homes = np.zeros((4, len(TypeKey)), dtype=np.int64)
    homes[:, TypeKey.KIND] = [0, 0, 1, 1]
    homes[:, TypeKey.AGE] = [0, 1, 1, 1]
    homes[:, TypeKey.CUSHION] = [0, 3, 3, 3]
    keys = np.full((2, len(TypeKey)), -1)
    keys[:, TypeKey.CUSHION] = 0
    keys[1, TypeKey.KIND] = 0
    mix = cal.cell_mix(keys, homes, np.array([1.0, 1.0, 1.0, 5.0]))
    assert mix[0, 1, 1] == pytest.approx(6 / 8)
    assert mix[1, 0, :2].tolist() == [0.5, 0.5]
    np.testing.assert_allclose(mix.sum(axis=(1, 2)), 1)


def test_only_who_finds_work_sooner_is_matched_not_the_overall_rate() -> None:
    simulated, measured = moments(0.2, 0.05, 0.2), moments(0.3, 0.05, 0.2)
    even = np.ones(SHAPE.finding.shape)
    np.testing.assert_allclose(cal.gaps(simulated, measured, even).finding, 0, atol=1e-12)
    measured.finding[0] = 0.5
    simulated.finding[1, 0, 0] = np.nan
    missing = cal.gaps(simulated, measured, even).finding
    assert (missing[0] > 0).all()
    assert missing[1, 0, 0] == 0
    assert missing.sum() == pytest.approx(0)


def responds(policies: PolicyArrays) -> tuple[Moments, np.ndarray]:
    """A stand-in for the economy where results follow directly from what people choose."""
    stop = policies.stop_search[0, JOB, :, 1][[0, 1, 2, 4]]
    found = moments(0.3, 0.0, policies.cut_share[:, JOB, 0, 0, 1])
    found.leaving[:] = stop
    return found, np.ones(SHAPE.finding.shape)


def test_calibration_stops_within_the_margin_and_reports_large_shifts() -> None:
    raw = toy_policies()
    target = responds(cal.apply(raw, replace(SHAPE, leaving=SHAPE.leaving + 0.6), MIX))[0]
    measured = moments(0.3, 0.0, target.spending_cut * 0.9)
    measured.leaving[:] = target.leaving
    found = cal.calibrate(raw, measured, responds, MIX)
    assert found.converged
    assert found.rounds < cal.ROUNDS
    np.testing.assert_allclose(responds(found.policies)[0].leaving, target.leaving, atol=0.005)
    np.testing.assert_allclose(found.shifts.cutting[:2], np.log(0.9), atol=0.02)
    assert any(one.startswith("leaving (0, 0)") for one in found.to_review)
    assert not any(one.startswith("cutting") for one in found.to_review)


def test_a_cell_already_within_its_margin_is_left_alone() -> None:
    raw = toy_policies()
    measured = responds(raw)[0]
    measured = replace(measured, leaving_margin=SHAPE.leaving + 0.005)
    measured.leaving[:] += np.array([0.004, 0.1, 0.1, 0.1])
    found = cal.calibrate(raw, measured, responds, MIX)
    np.testing.assert_array_equal(found.shifts.leaving[:, 0], 0)
    assert (found.shifts.leaving[:, 1:] > 0).all()


def test_spending_of_the_newly_hit_is_compared_with_those_in_work() -> None:
    def homes(spending: list[float], situation: list[int]) -> SimpleNamespace:
        counts = np.zeros((5, len(Situation)), dtype=np.int64)
        counts[:, JOB] = situation
        fixed = np.full(5, 100.0)  # in a category that can't be cut
        return SimpleNamespace(spending=np.column_stack([spending, fixed]), situations=counts)

    # Two homes lose a job, one had lost it before, two are in work.
    before = homes([10, 20, 50, 10, 30], [0, 0, 2, 0, 0])
    now = homes([6, 15, 5, 10, 33], [1, 1, 3, 0, 0])
    now.situations[2, Situation.SECOND_EARNER_LAID_OFF] = 1  # both are out now
    population = SimpleNamespace(
        before=SimpleNamespace(households=before),
        now=SimpleNamespace(households=now),
        weights=np.array([1.0, 2.0, 1.0, 1.0, 1.0]),
    )
    group = np.array([CategoryGroup.EATING_OUT, CategoryGroup.HOUSING])
    spent = cal._spending(population, group, np.array([0, 3, 0, 0, 3]))  # type: ignore[arg-type]
    np.testing.assert_allclose(
        spent, [[10, 0, 0, 40], [6, 0, 0, 30], [10, 0, 0, 30], [10, 0, 0, 33]]
    )
    fall = cal._fall(spent)
    np.testing.assert_allclose(fall[[0, 3]], [0.4, 1 - 0.75 / 1.1])
    assert np.isnan(fall[[1, 2]]).all()


def test_the_replay_keeps_savings_bands_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[np.ndarray] = []
    original = cal._spending

    def watch(population: Population, group: np.ndarray, band: np.ndarray) -> np.ndarray:
        seen.append(band)
        return original(population, group, band)

    monkeypatch.setattr(cal, "_spending", watch)
    snapshot = toy_snapshot()
    scenario = cal.quiet_scenario(SnapshotVersions.model_validate(VERSIONS), quarters=1)
    params = build_params(TOY_REGISTRY, scenario)
    cal.replay_of(snapshot, scenario, params, seed=1)(snapshot.policies)
    setup = prepare(snapshot, scenario, params)
    data = snapshot.households
    fixed = committed_total(setup.normal.committed, snapshot.bridge.category_group)
    months = cushion_months(
        data.hh_liquid_savings, fixed - data.hh_own_rent, data.hh_min_debt_payment
    )
    np.testing.assert_array_equal(seen[0], np.searchsorted(CUSHION_BANDS, months, side="right"))
    assert np.unique(seen[0]).size > 1


def test_shifts_are_capped_and_a_miss_is_reported() -> None:
    raw = toy_policies()
    found = cal.calibrate(raw, moments(0.3, 0.6, 0.2), responds, MIX)
    assert not found.converged
    assert found.shifts.leaving.max() == cal.LARGEST_SHIFT
    assert found.rounds == cal.ROUNDS


def test_nothing_measured_means_nothing_shifted() -> None:
    raw = toy_policies()
    found = cal.calibrate(raw, moments(np.nan, np.nan, np.nan), responds, MIX)
    assert found.converged
    assert found.rounds == 0
    np.testing.assert_allclose(found.policies.cut_share, raw.cut_share)


def test_the_held_out_check() -> None:
    simulated, seen = moments(0.3, 0.05, [0.3, 0.2, 0.2, 0.1]), moments(0.3, 0.05, np.nan, 0.0196)
    assert cal.held_out_check(simulated, seen) == cal.HeldOut(80, 1.0, True)
    seen.finding[0] = 0.315  # 1.5 sampling errors away
    assert cal.held_out_check(simulated, seen).passed
    seen.finding[0] = 0.325  # 2.5 away, in a fifth of the cells
    found = cal.held_out_check(simulated, seen)
    assert found.close == pytest.approx(0.8)
    assert not found.passed
    assert not cal.held_out_check(moments(0.3, 0, [0.1, 0.2, 0.2, 0.1]), seen).in_order
    assert not cal.held_out_check(simulated, moments(np.nan, 0, 0)).passed


def test_the_replay_measures_what_the_engine_does() -> None:
    snapshot = toy_snapshot(copies=60)
    scenario = cal.quiet_scenario(SnapshotVersions.model_validate(VERSIONS), quarters=6)
    replay = cal.replay_of(snapshot, scenario, build_params(TOY_REGISTRY, scenario), seed=1)
    raw = snapshot.policies
    usual, seekers = replay(raw)
    assert seekers.sum() > 0
    again, _ = replay(raw)
    np.testing.assert_array_equal(usual.finding, again.finding)

    quitting = replay(cal.apply(raw, replace(SHAPE, leaving=SHAPE.leaving + 1), MIX))[0]
    known = ~np.isnan(usual.leaving) & ~np.isnan(quitting.leaving)
    assert known.any()
    assert quitting.leaving[known].mean() > usual.leaving[known].mean()
    cutting = replay(cal.apply(raw, replace(SHAPE, cutting=SHAPE.cutting + 0.5), MIX))[0]
    known = ~np.isnan(usual.spending_cut)
    assert known.any()
    assert np.nanmean(usual.spending_cut) > 0
    assert np.nanmean(cutting.spending_cut) > np.nanmean(usual.spending_cut)
