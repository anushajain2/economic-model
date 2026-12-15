import dataclasses
from typing import Any

import numpy as np
import pytest
from ripple_engine import adoption as a
from ripple_engine import io_model
from ripple_engine.conventions import ActivityStatus
from ripple_engine.run import run
from ripple_engine.scenario import AiSettings
from ripple_engine.types import ContractError

from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.snapshot import scenario_dict, toy_params, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot()
META = SNAPSHOT.meta
PARAMS = toy_params()


def ai(**changes: Any) -> AiSettings:
    return AiSettings.model_validate(scenario_dict()["ai"] | changes)


def plan(**changes: Any) -> a.AiPlan:
    policy = {"ai_usage_tax": changes.pop("tax", 0.0)}
    settings = scenario_dict()["ai"] | changes
    return a.plan_ai(SNAPSHOT, toy_scenario(ai=settings, policy=policy), PARAMS)


# --- how much of each job AI can do ---


def test_time_weights_are_shared_within_each_occupation() -> None:
    weights = a.task_time_weights(
        np.array([4.0, 2.0, 5.0]), np.array([250.0, 50.0, 3.0]), np.array([0, 0, 1]), 2
    )
    np.testing.assert_allclose(weights, [1000 / 1100, 100 / 1100, 1.0])


def test_an_occupation_whose_tasks_take_no_time_is_an_error() -> None:
    with pytest.raises(ValueError, match="occupation 1"):
        a.task_time_weights(np.ones(2), np.array([1.0, 0.0]), np.array([0, 1]), 2)


def test_saving_matches_the_stored_exposure() -> None:
    np.testing.assert_allclose(plan().saving, SNAPSHOT.exposure.H[:, 1])
    np.testing.assert_allclose(plan().saving, toy.AI_SAVING)


def test_only_tested_activities_count_when_asked() -> None:
    status = np.array([ActivityStatus.REASONED, ActivityStatus.PHYSICAL])
    exposure = dataclasses.replace(SNAPSHOT.exposure, activity_status=status)
    reasoned = dataclasses.replace(SNAPSHOT, exposure=exposure)
    both = toy_scenario(ai=scenario_dict()["ai"] | {"evidence": "tested_and_reasoned"})
    tested = toy_scenario(ai=scenario_dict()["ai"] | {"evidence": "tested_only"})
    np.testing.assert_allclose(a.plan_ai(reasoned, both, PARAMS).saving, [0.3, 0.0])
    np.testing.assert_array_equal(a.plan_ai(reasoned, tested, PARAMS).saving, [0.0, 0.0])
    np.testing.assert_allclose(a.plan_ai(SNAPSHOT, tested, PARAMS).saving, [0.3, 0.0])


def test_evidence_setting_changes_use_but_not_what_ai_could_do() -> None:
    status = np.array([ActivityStatus.REASONED, ActivityStatus.PHYSICAL])
    exposure = dataclasses.replace(SNAPSHOT.exposure, activity_status=status)
    reasoned = dataclasses.replace(SNAPSHOT, exposure=exposure)
    tested = toy_scenario(ai=scenario_dict()["ai"] | {"evidence": "tested_only"})
    result = run(reasoned, tested, PARAMS, seed=1)
    everything = run(reasoned, toy_scenario(), PARAMS, seed=1)
    for series in (result.baseline, result.scenario):
        np.testing.assert_allclose(series["exposure.occupation"][-1], toy.AI_SAVING)
    assert (result.scenario["freed_hours.industry"] == 0).all()
    assert (everything.scenario["freed_hours.industry"] > 0).all()


def test_unknown_activity_status_is_rejected() -> None:
    exposure = dataclasses.replace(SNAPSHOT.exposure, activity_status=np.array([0, 3]))
    with pytest.raises(ContractError, match="activity_status"):
        dataclasses.replace(SNAPSHOT, exposure=exposure)


def test_limits_are_matched_to_their_own_task() -> None:
    exposure = SNAPSHOT.exposure
    limits = dataclasses.replace(
        exposure.task_weight,
        rows=np.array([2, 0]),
        cols=np.array([1, 0]),
        values=np.array([0.9, 0.5]),
    )
    same = {"limit_discount": limits, "limit_discount_low": limits, "limit_discount_high": limits}
    limited = dataclasses.replace(SNAPSHOT, exposure=dataclasses.replace(exposure, **same))
    np.testing.assert_allclose(a.plan_ai(limited, toy_scenario(), PARAMS).saving, [0.15, 0.0])


# --- is it cheaper than the worker? ---


def test_break_even_is_not_worth_it() -> None:
    assert a.cost_test(np.array([1.0, 0.999]), 1.0, 0.0).tolist() == [False, True]


# --- how fast it spreads ---


def test_curve_keeps_its_shape_at_any_speed() -> None:
    slow = a.s_curve(np.arange(41.0), 40.0, 8 / 40)
    fast = a.s_curve(np.arange(21.0), 20.0, 8 / 20)
    np.testing.assert_allclose(slow[::2], fast)
    steps = np.diff(a.s_curve(np.linspace(0, 1, 1001), 1.0, 8.0)) * 1000
    assert steps.max() == pytest.approx(2.07, abs=0.01)  # busiest moment against the average


def test_curve_stays_at_one_after_the_peak() -> None:
    np.testing.assert_array_equal(a.s_curve(np.array([4.0, 5.0, 40.0]), 4.0, 2.0), 1.0)


def test_first_simulated_quarter_already_has_some_ai_and_year_five_has_it_all() -> None:
    path = plan(years_to_peak=5).adoption
    today = SNAPSHOT.exposure.adoption_today
    assert path.shape == (21, 3, 2)
    np.testing.assert_array_equal(path[0], np.tile(today[:, None], 2))
    assert (path[1] > path[0]).all()
    np.testing.assert_allclose(path[20], 1.0)


def test_overrides_change_only_what_they_name() -> None:
    default = plan(spread=0.5).adoption
    clerks = {"occupation": "Clerks", "spread": 1.0, "years_to_peak": 2}
    changed = plan(spread=0.5, overrides=[clerks]).adoption
    np.testing.assert_array_equal(changed[:, :, 1], default[:, :, 1])
    np.testing.assert_allclose(changed[8, :, 0], 1.0)
    farm = {"industry": "Farm", "spread": 0.0, "years_to_peak": 1}
    changed = plan(spread=0.5, overrides=[farm]).adoption
    np.testing.assert_array_equal(changed[:, 1:], default[:, 1:])
    np.testing.assert_array_equal(changed[:, 0], SNAPSHOT.exposure.adoption_today[0])


def test_a_job_override_beats_an_industry_override() -> None:
    clerks = {"occupation": "Clerks", "spread": 1.0, "years_to_peak": 1}
    farm = {"industry": "Farm", "spread": 0.0, "years_to_peak": 1}
    for overrides in ([clerks, farm], [farm, clerks]):
        path = plan(spread=0.0, overrides=overrides).adoption
        assert path[4, 0, 0] == pytest.approx(1.0)
        assert path[4, 0, 1] == SNAPSHOT.exposure.adoption_today[0]


# --- hours and cost ---


def test_hours_accept_adoption_by_industry_or_by_job() -> None:
    by_industry = np.array([0.5, 0.0, 0.2])
    by_job = np.tile(by_industry[:, None], 2)
    jobs, hours = SNAPSHOT.labour.emp, SNAPSHOT.labour.hours
    passes = np.array([True, True])
    first = a.freed_hours(by_industry, jobs, hours, toy.AI_SAVING, passes)
    np.testing.assert_array_equal(first, a.freed_hours(by_job, jobs, hours, toy.AI_SAVING, passes))
    cut = np.full(3, 0.6)
    np.testing.assert_array_equal(
        io_model.labour_coefficients(jobs, toy.AI_SAVING, by_industry, cut, passes),
        io_model.labour_coefficients(jobs, toy.AI_SAVING, by_job, cut, passes),
    )


def test_ai_price_mixes_home_and_foreign_suppliers() -> None:
    price = io_model.ai_price(
        np.array([0.0, 0.5, 0.5]), np.array([0.0, 0.2, 0.0]), np.array([9.0, 2.0, 1.0]), np.ones(3)
    )
    assert price == pytest.approx(0.5 * (0.8 * 2 + 0.2) + 0.5)


# --- in a run ---


def last(**changes: Any) -> dict[str, Any]:
    policy = {"ai_usage_tax": changes.pop("tax", 0.0)}
    settings = scenario_dict()["ai"] | changes
    result = run(SNAPSHOT, toy_scenario(ai=settings, policy=policy), PARAMS, seed=1)
    return {name: value[-1] for name, value in result.scenario.items()}


def test_full_adoption_by_hand() -> None:
    """Every clerk hour freed = extra adoption x jobs needed x 520 x 0.3; AI costs 15% of pay."""
    values = last()
    extra = 1 - SNAPSHOT.exposure.adoption_today
    jobs = values["output.industry"] * toy.WORKERS_PER_UNIT[:, 0] / toy.DOLLARS_PER_UNIT
    hours = extra * jobs * 520 * 0.3
    np.testing.assert_allclose(values["freed_hours.industry"], hours)
    np.testing.assert_allclose(values["freed_hours.occupation"], [hours.sum(), 0.0])
    np.testing.assert_allclose(values["ai_spending.industry"], hours * 30 * 0.15)
    assert values["taxes.ai.total"] == 0.0


def test_ai_tax_is_a_share_of_what_is_actually_spent() -> None:
    values = last(tax=0.1)
    spent = values["ai_spending.industry"].sum()
    assert spent > 0
    assert values["taxes.ai.total"] == pytest.approx(0.1 * spent, rel=1e-12)


def test_ai_purchases_reach_the_supplier() -> None:
    result = run(SNAPSHOT, toy_scenario(), PARAMS, seed=1)
    bought = result.scenario["ai_spending.industry"].sum(axis=1) / result.scenario["prices.ai"]
    made = result.diff["output.industry"] @ (np.eye(3) - toy.A).T
    extra = made - result.diff["demand.home.industry"]
    np.testing.assert_allclose(extra[:, 2], bought, rtol=1e-9)
    np.testing.assert_allclose(extra[:, :2], 0.0, atol=1e-3)


def test_ai_too_dear_to_use_changes_nothing() -> None:
    exposure = dataclasses.replace(SNAPSHOT.exposure, ai_cost_share=np.full(2, 0.6))
    dear = dataclasses.replace(SNAPSHOT, exposure=exposure)
    settings = scenario_dict()["ai"] | {"ai_cost_scale": 2.0}
    result = run(dear, toy_scenario(ai=settings), PARAMS, seed=1)
    for name, change in result.diff.items():
        if name not in ("adoption.industry", "ai_cost.occupation"):
            assert (change == 0).all(), name
