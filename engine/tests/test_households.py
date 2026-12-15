from dataclasses import replace

import numpy as np
import pytest
from ripple_engine import households as h
from ripple_engine.conventions import CategoryGroup, HouseholdKind, Situation, Status, TypeKey
from ripple_engine.types import ContractError

from tests.fixtures import records
from tests.fixtures.toy.policies import toy_policies
from tests.fixtures.toy.snapshot import toy_snapshot

DATA = toy_snapshot().households
POLICIES = toy_policies()
EATING_OUT = CategoryGroup.EATING_OUT
MAIN, SECOND = Situation.MAIN_EARNER_LAID_OFF, Situation.SECOND_EARNER_LAID_OFF


def situations(**persons: object) -> np.ndarray:
    """Situations of one household with two earners, the first paid more."""
    data = replace(
        DATA,
        **{n: getattr(DATA, n)[:1] for n in vars(DATA) if n.startswith("hh_")},
        **{n: getattr(DATA, n)[:2] for n in vars(DATA) if n.startswith("p_")},
    )
    data = replace(data, p_household=np.array([0, 0]))
    extra = {"before": np.zeros((1, len(Situation)), np.int64), "paid": 0.0, "prices": 0.0}
    extra |= {name: persons.pop(name) for name in tuple(persons) if name in extra}
    people = records.people(2, **{"wage": 100.0, "pay_before": 100.0} | persons)
    found = h.detect_situations(
        extra["before"],  # type: ignore[arg-type]
        people,
        np.array([0, 1]),
        data,
        np.array([extra["paid"]]),
        extra["prices"],  # type: ignore[arg-type]
        0.005,
        0.55,
        0.95,
    )
    return found[0]


def active(**persons: object) -> set[Situation]:
    return {Situation(i) for i in np.flatnonzero(situations(**persons))}


def test_situations() -> None:
    out, work, gig = Status.UNEMPLOYED, Status.EMPLOYED, Status.GIG_PART_TIME
    assert active() == set()
    assert active(status=[out, work]) == {MAIN}
    assert active(status=[work, Status.RETRAINING]) == {SECOND}
    assert active(status=[out, work], ui_weeks_left=13) == {MAIN, Situation.BENEFITS_ENDING}
    assert active(status=[out, work], ui_weeks_left=14) == {MAIN}
    lower = {"status": [work, work], "wage": [90.0, 100.0]}
    assert active(**lower) == set()  # nobody was laid off, so this was a choice
    assert active(**lower, laid_off=[True, False]) == {Situation.HOURS_OR_PAY_CUT}
    assert active(status=[gig, work], laid_off=[True, False]) == {Situation.HOURS_OR_PAY_CUT}
    assert active(paid=5.0) == {Situation.REGULAR_PAYMENT}
    assert active(prices=-0.006) == {Situation.PRICES_FALL}
    assert active(prices=-0.004) == set()
    assert active(low_offer=[True, False]) == {Situation.LOWER_PAID_OFFER}
    assert active(can_retrain=[False, True]) == {Situation.RETRAINING_AVAILABLE}


def test_situations_count_quarters_and_start_again() -> None:
    before = np.zeros((1, len(Situation)), np.int64)
    before[0, [MAIN, SECOND]] = 3
    found = situations(before=before, status=[Status.UNEMPLOYED, Status.EMPLOYED])
    assert (found[MAIN], found[SECOND]) == (4, 0)


def test_the_best_paid_adult_is_the_main_earner() -> None:
    rank = h.earner_rank(DATA)
    main = np.flatnonzero(rank == 0)
    assert sorted(DATA.p_household[main]) == list(range(DATA.hh_weight.size))
    best = np.zeros(DATA.hh_weight.size)
    np.maximum.at(best, DATA.p_household, DATA.p_wage)
    np.testing.assert_array_equal(DATA.p_wage[main], best[DATA.p_household[main]])


# --- which policy applies ---


def test_the_most_specific_policy_row_wins() -> None:
    keys = np.full((3, len(TypeKey)), -1)
    keys[1, TypeKey.KIND] = HouseholdKind.SINGLE
    keys[2, [TypeKey.KIND, TypeKey.CUSHION]] = [HouseholdKind.SINGLE, 0]
    table = h.type_table(
        replace(POLICIES, type_keys=keys), DATA, h.earner_rank(DATA), np.array([0, 1])
    )
    rows = table.lookup(np.full(DATA.hh_weight.size, 0.5))
    single = DATA.hh_kind == HouseholdKind.SINGLE
    assert set(rows[single]) == {2}
    assert set(rows[~single]) == {0}
    assert set(table.lookup(np.full(DATA.hh_weight.size, 2.0))[single]) == {1}


def test_a_household_without_a_policy_is_an_error() -> None:
    keys = np.zeros((1, len(TypeKey)), dtype=np.int64)
    table = h.type_table(
        replace(POLICIES, type_keys=keys), DATA, h.earner_rank(DATA), np.array([0, 1])
    )
    with pytest.raises(ContractError, match="no policy"):
        table.lookup(np.full(DATA.hh_weight.size, 0.5))


def test_the_youngest_child_decides() -> None:
    children = np.array([[0, 0, 0], [0, 2, 1], [1, 0, 3], [0, 0, 1]])
    assert h.youngest_child(children).tolist() == [0, 2, 1, 3]


def test_plans_last_four_quarters_then_repeat() -> None:
    cut = POLICIES.cut_share.copy()
    cut[0, MAIN, EATING_OUT, :, 1] = [0.1, 0.2, 0.3, 0.4]
    policies = replace(POLICIES, cut_share=cut)
    for quarters, expected in ((1, 0.1), (3, 0.3), (4, 0.4), (9, 0.4)):
        found = np.zeros((1, len(Situation)), np.int64)
        found[0, MAIN] = quarters
        plan = h.combine_policies(found, np.array([0]), policies)
        assert plan.cut[0, EATING_OUT] == expected


# --- what counts as a lasting change in pay ---


def test_lasting_pay_changes_leave_out_what_policies_already_cover() -> None:
    n, data = DATA.p_status.size, DATA
    people = records.people(n, status=data.p_status, wage=data.p_wage, pay_before=data.p_wage)
    np.testing.assert_allclose(h.lasting_pay_change(people, data, 0.55, 0.95), 0.0)

    workers = np.flatnonzero(data.p_status == Status.EMPLOYED)[:4]
    promoted, demoted, left, waiting = workers
    wage, status, laid_off = data.p_wage.copy(), data.p_status.copy(), np.zeros(n, np.bool_)
    wage[promoted] += 100
    wage[demoted] *= 0.5
    laid_off[demoted] = True
    status[left], status[waiting] = Status.RETIRED, Status.UNEMPLOYED
    pension = np.zeros(n)
    pension[left] = 900.0
    changed = replace(people, wage=wage, status=status, laid_off=laid_off, pension=pension)
    found = h.lasting_pay_change(changed, data, 0.55, 0.95)
    assert found[promoted] == pytest.approx(100)
    assert found[left] == pytest.approx(900 - data.p_wage[left])
    assert (found[demoted], found[waiting]) == (0.0, 0.0)


# --- spending ---

GROUPS = np.array([CategoryGroup.HOUSING, CategoryGroup.GROCERIES, EATING_OUT])


def test_normal_spending_undoes_cuts_already_made() -> None:
    cut = np.zeros((1, 6))
    cut[0, EATING_OUT] = 0.5
    normal = h.normal_spending(np.array([[900.0, 300.0, 50.0]]), GROUPS, cut)
    assert normal.committed.tolist() == [[900.0, 0.0, 0.0]]
    assert normal.flexible.tolist() == [[0.0, 300.0, 100.0]]
    cut[0, EATING_OUT] = 1.0
    with pytest.raises(ContractError, match="whole spending group"):
        h.normal_spending(np.array([[900.0, 300.0, 0.0]]), GROUPS, cut)


def test_spending_never_goes_negative() -> None:
    normal = h.SpendingPlan(np.array([[900.0, 0.0, 0.0]]), np.array([[0.0, 300.0, 100.0]]))
    plan = h.HouseholdPlan(np.zeros((1, 6)), np.ones(1), np.array([0]), np.array([-1]))
    _, flexible = h.planned_spending(normal, GROUPS, plan, np.array([-5_000.0]), np.ones(3))
    assert flexible.tolist() == [[0.0, 0.0, 0.0]]


def test_only_housing_ignores_price_changes() -> None:
    groups = np.array([CategoryGroup.HOUSING, CategoryGroup.OTHER_COMMITTED, EATING_OUT])
    normal = h.SpendingPlan(np.array([[900.0, 100.0, 0.0]]), np.array([[0.0, 0.0, 100.0]]))
    plan = h.HouseholdPlan(np.zeros((1, 6)), np.zeros(1), np.array([0]), np.array([-1]))
    fixed, flexible = h.planned_spending(normal, groups, plan, np.zeros(1), np.full(3, 0.5))
    assert fixed.tolist() == [[900.0, 50.0, 0.0]]
    assert flexible.tolist() == [[0.0, 0.0, 100.0]]


def test_steady_factor_restores_the_base_year_total() -> None:
    """The second household has run out of money, so only the first one adjusts."""
    fixed = np.array([[900.0, 0.0, 0.0], [900.0, 0.0, 0.0]])
    flexible = np.array([[0.0, 300.0, 100.0], [0.0, 300.0, 0.0]])
    weights, free = np.array([2.0, 1.0]), np.array([True, False])
    target = np.array([2_700.0, 900.0, 300.0])
    factor = h.steady_factor(target, fixed, flexible, free, GROUPS, weights)
    assert factor.tolist() == [1.0, 1.0, 1.5]


def test_a_household_without_fixed_costs_never_runs_out() -> None:
    assert h.cushion_months(np.array([100.0]), np.zeros(1), np.zeros(1))[0] == np.inf
