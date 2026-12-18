"""What happens to people inside a quarter, checked on full runs."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from ripple_engine import households, io_model, quarter
from ripple_engine import matching as m
from ripple_engine.conventions import Situation, Status
from ripple_engine.measures import Population
from ripple_engine.run import run_baseline, simulate_quarters
from ripple_engine.scenario import Scenario
from ripple_engine.setup import prepare
from ripple_engine.state import initial_persons
from ripple_engine.types import Snapshot

from tests.fixtures.toy import law
from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

LEAN = toy_scenario(companies={"behaviour": "lean"})


def follow(snapshot: Snapshot, scenario: Scenario) -> list[Population]:
    params = toy_params()
    normal = run_baseline(snapshot, scenario, params, 1).quarters
    quarters = simulate_quarters(prepare(snapshot, scenario, params), 1, normal)
    return [population for population, _ in quarters]


RUN = follow(toy_snapshot(copies=5), LEAN)


def test_only_people_who_were_laid_off_can_claim() -> None:
    for population in RUN:
        people = population.now.persons
        assert not (people.ui_weeks_left[~people.laid_off] > 0).any()
    assert any((one.now.persons.ui_weeks_left > 0).any() for one in RUN)


def test_everyone_who_keeps_their_job_gets_local_pay_changes() -> None:
    moved = 0.0
    for population in RUN:
        before, now = population.before, population.now
        old, new = before.persons, now.persons
        stayed = (old.status == Status.EMPLOYED) & (new.status == Status.EMPLOYED)
        for name in ("industry", "occupation", "state", "hours", "pay_before"):
            if name != "pay_before":
                stayed &= getattr(old, name) == getattr(new, name)
        local = now.labour.wage / before.labour.wage
        expected = old.wage * local[old.state, np.maximum(old.occupation, 0)]
        same = np.isclose(new.wage, expected, rtol=1e-12)
        assert same[stayed].mean() > 0.95  # a few left and were hired back for other pay
        moved = max(moved, float(np.abs(local - 1).max()))
    assert moved > 1e-3


def test_raises_count_as_a_lasting_change_in_income() -> None:
    """Pay tax is 10%, so households keep at least 90% of the first raises."""
    scenario, params = toy_scenario(), toy_params()
    snapshot = toy_snapshot()
    normal = run_baseline(snapshot, scenario, params, 1).quarters
    population, outputs = next(simulate_quarters(prepare(snapshot, scenario, params), 1, normal))
    raises = outputs.plan.raises.sum()
    kept = population.weights @ population.flows.lasting_change
    assert raises > 0
    assert 0.9 * raises <= kept < raises


def test_retraining_ends_with_a_wider_search() -> None:
    """Everyone retrains at the first chance, for two quarters."""
    snapshot = toy_snapshot(copies=5)
    certain = np.zeros_like(snapshot.policies.retrain)
    certain[:, [Situation.MAIN_EARNER_LAID_OFF, Situation.SECOND_EARNER_LAID_OFF]] = 1.0
    policies = replace(snapshot.policies, retrain=certain)
    people = [one.now.persons for one in follow(replace(snapshot, policies=policies), LEAN)]
    training = [one.status == Status.RETRAINING for one in people]
    assert training[-1].any()
    finished = 0
    for before, middle, after, now in zip(people, people[1:], people[2:], people[3:], strict=False):
        started = (before.status != Status.RETRAINING) & (middle.status == Status.RETRAINING)
        assert (after.status[started] == Status.RETRAINING).all()
        assert now.retrained[started].all()
        again = now.status[started] == Status.RETRAINING
        assert (now.retraining_left[started][again] == 2).all()
        finished += int(started.sum())
    assert finished > 0


def test_people_grow_old_enough_to_claim_early() -> None:
    snapshot = toy_snapshot(copies=5)
    certain = np.ones_like(snapshot.policies.early_claim)
    aged = replace(snapshot.households, p_age=np.full_like(snapshot.households.p_age, 61))
    changed = replace(
        snapshot, households=aged, policies=replace(snapshot.policies, early_claim=certain)
    )
    retired = [(one.now.persons.status == Status.RETIRED).sum() for one in follow(changed, LEAN)]
    assert len(set(retired[:4])) == 1  # everyone is 61 for the first year
    assert retired[4] > retired[3]


def test_a_wage_subsidy_raises_the_staff_companies_want() -> None:
    """Openings rise by response x subsidy / wages x everyone wanted."""
    policy = {
        "corporate_tax": {"mode": "points", "change": 0.2},
        "revenue_use": {"wage_subsidy": 1.0, "deficit_reduction": 0.0},
    }
    no_ai = toy_scenario().ai.model_dump() | {"spread": 0.0}
    scenario, snapshot = toy_scenario(ai=no_ai, policy=policy), toy_snapshot()
    found = []
    for response in (0.0, 1.0):
        usual = toy_params()
        params = replace(usual, values={**usual.values, "jobs.subsidy_response": response})
        normal = run_baseline(snapshot, scenario, params, 1).quarters
        population, outputs = next(
            simulate_quarters(prepare(snapshot, scenario, params), 1, normal)
        )
        found.append(outputs.jobs.openings.sum())
        share = outputs.companies.subsidy.sum() / outputs.companies.wages.sum()
    made = population.now.economy.output / population.before.economy.output
    staff = snapshot.labour.emp.sum(axis=1) * made  # the tax itself trims investment
    wanted = staff @ (1 + snapshot.labour.vacancy_rate)
    assert found[1] - found[0] == pytest.approx(share * wanted, rel=1e-3)


def test_redeployed_people_meet_extra_demand_before_anyone_is_hired() -> None:
    """10 workers per unit, or 8 if every freed hour went into output. Normal output is 100."""
    kept, all_used = np.array([[10.0]]), np.array([[8.0]])
    wanted = [
        io_model.staff_needed(kept, all_used, np.array([output]), np.array([100.0]))[0, 0]
        for output in (90.0, 100.0, 120.0, 130.0)
    ]
    assert wanted == [900.0, 1_000.0, 1_000.0, 1_040.0]


def test_nobody_leaves_gig_work_for_lower_pay() -> None:
    offers, old, wants = np.array([500.0, 600.0]), np.full(2, 1_000.0), np.full(2, 0.4)
    assert m.accept(offers, old, wants, np.full(2, 550.0)).tolist() == [False, True]


def test_rent_owners_save_is_income_and_housing_but_not_cash() -> None:
    """With $500 more of both, nothing a household can spend changes, nor does its cushion."""
    plain, scenario, params = toy_snapshot(), toy_scenario(), toy_params()
    data = plain.households
    owned = np.full(data.hh_weight.size, 500.0)
    total = data.hh_housing_cost + data.hh_committed_other + data.hh_flexible_budget
    spending = total[:, None] * data.hh_budget_shares
    spending[:, 0] += owned
    changed = replace(
        data,
        hh_housing_cost=data.hh_housing_cost + owned,
        hh_budget_shares=spending / spending.sum(axis=1, keepdims=True),
        hh_own_rent=owned,
    )
    richer = replace(plain, households=changed)
    before, after = prepare(plain, scenario, params), prepare(richer, scenario, params)
    np.testing.assert_allclose(after.normal.flexible, before.normal.flexible)
    first, _ = next(simulate_quarters(before, 1, None))
    second, _ = next(simulate_quarters(after, 1, None))
    for name in ("federal_tax", "state_tax", "payroll_tax"):
        np.testing.assert_allclose(getattr(second.flows, name), getattr(first.flows, name))
    np.testing.assert_allclose(second.flows.disposable, first.flows.disposable + 500)
    np.testing.assert_allclose(
        second.now.households.savings, first.now.households.savings, atol=1e-6
    )


def test_payments_on_debts_come_out_of_savings() -> None:
    plain, scenario, params = toy_snapshot(), toy_scenario(), toy_params()
    owing = np.full(plain.households.hh_weight.size, 200.0)
    data = replace(
        plain.households,
        hh_min_debt_payment=owing,
        hh_liquid_savings=plain.households.hh_liquid_savings + 1_000,
    )
    setup = prepare(replace(plain, households=data), scenario, params)
    population, _ = next(simulate_quarters(setup, 1, None))
    flows = population.flows
    np.testing.assert_allclose(flows.debt_payments, owing)
    first, _ = next(simulate_quarters(prepare(plain, scenario, params), 1, None))
    np.testing.assert_allclose(flows.disposable, first.flows.disposable - 200)


def test_people_without_a_base_year_job_go_back_to_usual_hours() -> None:
    """Two people work 600 hours while their partner is out of work. One worked 300 in the base
    year and goes back to that at half the pay. The other had no job then, and stays at the 600
    that are usual for the occupation."""
    snapshot = toy_snapshot()
    base = snapshot.households.p_hours.copy()
    base[:2] = 300.0, 0.0
    homes = replace(snapshot.households, p_hours=base)
    labour = replace(snapshot.labour, hours=np.full_like(snapshot.labour.hours, 600.0))
    setup = prepare(
        replace(snapshot, households=homes, labour=labour), toy_scenario(), toy_params()
    )
    persons = initial_persons(setup.snapshot)
    longer = np.arange(base.size) < 2
    persons = replace(
        persons,
        hours=np.where(longer, 600.0, persons.hours),
        wage=np.where(longer, 9_000.0, persons.wage),
        longer_hours=longer,
    )
    calm = np.full(homes.hh_weight.size, -1)
    plan = SimpleNamespace(situation=calm)
    after = quarter._normal_hours(persons, plan, setup)  # type: ignore[arg-type]
    assert after.hours[:2].tolist() == [300, 600]
    assert after.wage[:2].tolist() == [4_500, 9_000]
    assert not after.longer_hours.any()


def test_other_means_take_up_changes_in_what_a_home_earns() -> None:
    """A home that pays 300 stops when it earns less. One that gets 300 needs less when it earns
    more. Nothing else changes them."""
    base = np.array([300.0, 300.0, 300.0, 300.0, -300.0, -300.0, -300.0, -300.0, 0.0])
    change = np.array([-50.0, 0.0, 100.0, 400.0, 50.0, 0.0, -100.0, -400.0, 70.0])
    found = households.other_means(base, change)
    assert found.tolist() == [300, 300, 200, 0, -300, -300, -200, 0, 0]


def test_other_means_are_income_that_is_not_taxed() -> None:
    plain, scenario, params = toy_snapshot(rules=law.FULL), toy_scenario(), toy_params()
    n = plain.households.hh_weight.size
    helped = replace(plain, households=replace(plain.households, hh_other_means=np.full(n, 300.0)))
    first, _ = next(simulate_quarters(prepare(plain, scenario, params), 1, None))
    second, _ = next(simulate_quarters(prepare(helped, scenario, params), 1, None))
    means = second.flows.other_means
    assert (np.abs(means - 300) < 5).mean() > 0.5  # less for homes where someone found a job
    np.testing.assert_allclose(second.flows.disposable, first.flows.disposable + means)
    np.testing.assert_allclose(second.flows.federal_tax, first.flows.federal_tax)


def test_savings_in_retirement_plans_come_out_of_pay_before_tax() -> None:
    """Workers put 5% of wages into a plan untaxed and employers add 4% of pay."""
    plain, scenario, params = toy_snapshot(rules=law.FULL), toy_scenario(), toy_params()
    n = plain.households.hh_weight.size
    saving = replace(
        plain.households, hh_plan_own=np.full(n, 0.05), hh_plan_employer=np.full(n, 0.04)
    )
    first, _ = next(simulate_quarters(prepare(plain, scenario, params), 1, None))
    second, _ = next(
        simulate_quarters(prepare(replace(plain, households=saving), scenario, params), 1, None)
    )
    before, after = first.flows, second.flows
    saved = before.wages * (0.05 * law.CASH_SHARE + 0.04)
    np.testing.assert_allclose(after.plan_savings, saved)
    assert (after.plan_savings[before.wages == 0] == 0).all()
    np.testing.assert_allclose(after.payroll_tax, before.payroll_tax)
    assert (after.federal_tax <= before.federal_tax + 1e-9).mean() > 0.5
    taxes = after.federal_tax + after.state_tax - before.federal_tax - before.state_tax
    np.testing.assert_allclose(after.disposable, before.disposable - saved - taxes)


def test_each_part_of_what_owners_are_paid_is_taxed_its_own_way() -> None:
    plain, scenario, params = toy_snapshot(rules=law.FULL), toy_scenario(), toy_params()
    n = plain.households.hh_weight.size

    def tax(business: float, dividends: float) -> float:
        parts = replace(
            plain.households,
            hh_business_part=np.full(n, business),
            hh_dividend_part=np.full(n, dividends),
        )
        setup = prepare(replace(plain, households=parts), scenario, params)
        flows = next(simulate_quarters(setup, 1, None))[0].flows
        return float(plain.households.hh_weight @ flows.federal_tax)

    assert tax(0.0, 0.0) < tax(0.0, 1.0) < tax(1.0, 0.0)


def test_people_who_lose_a_job_claim_benefit_at_the_usual_rate() -> None:
    """Laid off: a claim when the draw is under take-up. Leaving in a normal quarter: under
    take-up x the share who lost their job. Quitting ends any claim already running."""
    snapshot = toy_snapshot()
    labour = replace(snapshot.labour, ui_take_up=np.full(3, 0.6), job_loss_share=np.full(3, 0.5))
    setup = prepare(replace(snapshot, labour=labour), toy_scenario(), toy_params())
    persons = initial_persons(setup.snapshot)
    n = persons.status.size
    working = np.flatnonzero((persons.status == Status.EMPLOYED) & (persons.industry >= 0))[:6]
    laid_off, quits = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    laid_off[working[:3]], quits[working[3:]] = True, True
    draws = np.ones(n)
    draws[working] = [0.5, 0.7, 0.2, 0.2, 0.4, 0.1]
    before = replace(persons, ui_weeks_left=np.where(quits, 5, persons.ui_weeks_left))
    after = quarter._leave(before, laid_off, quits, setup, draws)
    weeks = setup.snapshot.rules.ui_weeks[persons.state[working]]
    claimed = after.ui_weeks_left[working]
    assert claimed.tolist() == (weeks * [1, 0, 1, 1, 0, 1]).tolist()
    assert (after.status[working] == Status.UNEMPLOYED).all()
