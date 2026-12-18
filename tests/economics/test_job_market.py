"""Engine 6: hand-worked searching, hiring and pay, and which way results must move."""

from itertools import product

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ripple_engine import matching as m
from ripple_engine import wages as w
from ripple_engine.conventions import Status
from ripple_engine.run import run, run_baseline, simulate
from ripple_engine.setup import Channels, prepare
from ripple_engine.types import SparseMatrix

from tests.fixtures import records
from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

pytestmark = pytest.mark.economics

NEVER = np.zeros(1)
SURE = np.ones(1)


def network(moves: list[list[float]]) -> m.SearchNetwork:
    rows, cols = np.nonzero(np.array(moves))
    size = (len(moves), len(moves))
    usual = SparseMatrix(rows, cols, np.array(moves)[rows, cols], size)
    nothing = SparseMatrix(rows[:0], cols[:0], np.zeros(0), size)
    return m.search_network(usual, nothing)


# --- worked by hand ---


@pytest.mark.parametrize(
    ("seekers", "openings", "expected"),
    [(400.0, 100.0, 100.0), (40.0, 100.0, 31.6228), (400.0, 10.0, 10.0)],
)
def test_jm_1_hires(seekers: float, openings: float, expected: float) -> None:
    """0.5 x sqrt(seekers x openings), but never more than either."""
    made = m.hires(np.array([[seekers]]), np.array([[openings]]), 0.5, 0.5)
    assert made[0, 0] == pytest.approx(expected, abs=1e-4)


def test_jm_2_people_look_where_jobs_they_can_do_are_open() -> None:
    """Equal chances of staying or switching, but three times as many openings at home."""
    shares = m.search_shares(network([[0.5, 0.5], [0.0, 1.0]]), np.array([[30.0, 10.0]]))
    assert shares[0, 0, :2].tolist() == [0.75, 0.25]


def test_jm_2_nothing_open() -> None:
    net = network([[0.5, 0.5], [0.0, 1.0]])
    shares = m.search_shares(net, np.zeros((1, 2)))
    assert (shares == 0).all()
    place = np.zeros(1, dtype=np.int64)
    assert m.choose_target(net, shares, place, place, place, np.array([0.5]))[0] == -1


def test_jm_3_pay_follows_openings_per_seeker() -> None:
    """Twice as many openings per seeker as usual raises pay 5% when the response is 0.05."""
    tightness = w.relative_tightness(
        np.array([[20.0]]), np.array([[10.0]]), np.array([[10.0]]), np.array([[10.0]])
    )
    wage, floor = np.array([[10_000.0]]), np.array([[3_770.0]])
    assert w.update_wages(wage, tightness, 0.05, floor)[0, 0] == pytest.approx(10_500)
    low = w.update_wages(np.array([[3_800.0]]), np.zeros((1, 1)), 0.05, floor)
    assert low[0, 0] == 3_770  # 5% less would be below the minimum wage


def test_pay_pressure_is_at_most_twice_normal() -> None:
    """A market with 1,000 times the usual openings per seeker presses on pay like one with
    twice as many, so pay rises at most 1% a quarter when the response is 0.01."""
    usual = np.full((1, 2), 10.0)
    tightness = w.relative_tightness(
        np.array([[1_000.0, 15.0]]), np.array([[1.0, 10.0]]), usual, usual
    )
    assert tightness.tolist() == [[2.0, 1.5]]
    wage = np.full((1, 2), 10_000.0)
    raised = w.update_wages(wage, tightness, 0.01, np.zeros((1, 2)))
    np.testing.assert_allclose(raised, [[10_100.0, 10_050.0]])


def test_offers_are_compared_with_the_lowest_pay_people_accept() -> None:
    """Someone who earned $1,000 and wants at least 90% turns down $850 and takes $920."""
    offers = np.array([850.0, 920.0])
    old, wants, now = np.full(2, 1_000.0), np.full(2, 0.9), np.zeros(2)
    assert m.accept(offers, old, wants, now).tolist() == [False, True]


def test_gig_work_is_taken_once_people_would_accept_its_pay() -> None:
    assert m.takes_gig(np.array([0.6, 0.5]), 0.55).tolist() == [False, True]


def test_early_claims_start_at_62() -> None:
    persons = records.people(2, status=Status.UNEMPLOYED)
    both, nobody = np.ones(2, dtype=np.bool_), np.zeros(2, dtype=np.bool_)
    chances = m.Chances(
        retrain=np.zeros(2),
        move=np.zeros(2),
        stop_search=np.zeros(2),
        early_claim=np.ones(2),
        partner_more_hours=np.zeros(2),
        partner_start_search=np.zeros(2),
    )
    choices = m.household_choices(
        persons,
        both,
        nobody,
        chances,
        np.array([61, 63]),
        62,
        nobody,
        np.full(2, 520.0),
        0.0,
        np.zeros((4, 2)),
    )
    assert choices.claims.tolist() == [False, True]


def test_new_work_appears_where_ai_does_part_of_the_job() -> None:
    """Half a new job for each of 1,000 lost. Weights: 100 x 0.5 x 0.5 and 100 x 0.2 x 0.8."""
    made = m.new_work_openings(
        1_000.0, 0.5, np.array([100.0, 100.0, 100.0]), np.array([0.5, 0.2, 0.0])
    )
    np.testing.assert_allclose(made, [500 * 25 / 41, 500 * 16 / 41, 0.0])
    assert made.sum() == pytest.approx(500)


# --- rules for any numbers ---

counts = st.floats(0, 1e6)


@given(counts, counts, st.floats(0.01, 2), st.floats(0.3, 0.7))
def test_hires_never_exceed_people_or_jobs(
    seekers: float, openings: float, mu: float, alpha: float
) -> None:
    made = m.hires(np.array([[seekers]]), np.array([[openings]]), mu, alpha)[0, 0]
    assert 0 <= made <= min(seekers, openings)


@settings(deadline=None)
@given(st.integers(0, 2**32))
def test_search_shares_add_up_and_seekers_are_kept(seed: int) -> None:
    rng = np.random.default_rng(seed)
    net = network((rng.random((4, 4)) * (rng.random((4, 4)) < 0.6) + 0.1 * np.eye(4)).tolist())
    openings = rng.random((2, 4)) + 0.01
    shares = m.search_shares(net, openings)
    for origin in range(4):
        mine = net.origin == origin
        np.testing.assert_allclose(shares[:, 0, mine].sum(axis=1), 1.0)
    seekers = rng.random((2, 3, 4)) * np.array([1.0, 0.0, 0.0])[None, :, None]
    looking = m.effective_seekers(net, shares, seekers)
    np.testing.assert_allclose(looking.sum(axis=1), seekers.sum(axis=(1, 2)))


def test_people_apply_where_the_shares_say() -> None:
    net = network([[0.5, 0.5], [0.2, 0.8]])
    shares = m.search_shares(net, np.array([[30.0, 10.0], [10.0, 40.0]]))
    n = 100_000
    draws = (np.arange(n) + 0.5) / n
    zero = np.zeros(n, dtype=np.int64)
    for state, origin in product(range(2), range(2)):
        target = m.choose_target(net, shares, zero + state, zero, zero + origin, draws)
        wanted = shares[state, 0, net.origin == origin][0]
        assert (target == 0).mean() == pytest.approx(wanted, abs=2e-5)


# --- in full runs ---

SNAPSHOT = toy_snapshot(copies=40)


def diff(**changes: object) -> dict[str, np.ndarray]:
    return dict(run(SNAPSHOT, toy_scenario(**changes), toy_params(), seed=1).diff)


def test_companies_that_cut_jobs_leave_more_people_out_of_work() -> None:
    lean, default, grow = (
        diff(companies={"behaviour": name}) for name in ("lean", "reasoned_default", "grow")
    )
    for name, sign in (("employment.total", -1), ("unemployment.total", 1), ("wages.total", -1)):
        order = [sign * float(one[name][-4:].mean()) for one in (lean, default, grow)]
        assert order[0] > order[1] > order[2], name
    assert lean["employment.total"][-1] < 0


def test_most_displaced_people_are_accounted_for() -> None:
    """Everyone ever laid off is on exactly one path."""
    paths = diff(companies={"behaviour": "lean"})["displaced.paths"]
    assert (paths.sum(axis=1)[1:] >= paths.sum(axis=1)[:-1] - 1e-6).all()
    assert paths[-1].sum() > 0


def test_lost_pay_means_less_spending_elsewhere() -> None:
    """The second round: with spending held at its normal level, fewer jobs go."""
    scenario, params = toy_scenario(companies={"behaviour": "lean"}), toy_params()
    normal = run_baseline(SNAPSHOT, scenario, params, 1, keep_spending=True)
    both = {
        spending: simulate(
            prepare(SNAPSHOT, scenario, params, Channels(spending=spending)), 1, normal.quarters
        )
        for spending in (True, False)
    }
    assert both[True]["spending.total"][-1] < both[False]["spending.total"][-1]
    assert both[True]["employment.total"][-1] < both[False]["employment.total"][-1]


def test_new_kinds_of_work_bring_jobs_back() -> None:
    without, with_new = (
        diff(companies={"behaviour": "lean"}, new_work_per_job_automated=value)
        for value in (0.0, 1.0)
    )
    assert with_new["employment.total"][-1] > without["employment.total"][-1]


def test_a_wage_subsidy_adds_jobs() -> None:
    policy = {
        "corporate_tax": {"mode": "points", "change": 0.2},
        "revenue_use": {"wage_subsidy": 1.0, "deficit_reduction": 0.0},
    }
    subsidy = diff(companies={"behaviour": "lean"}, policy=policy)
    without = diff(
        companies={"behaviour": "lean"}, policy={"corporate_tax": policy["corporate_tax"]}
    )
    assert subsidy["wage_subsidy.total"][-1] > 0
    assert subsidy["employment.total"][-4:].mean() > without["employment.total"][-4:].mean()


SWITCHES = ("spending", "prices", "dividends", "ai_spending", "government", "job_switching")


@pytest.mark.parametrize("on", list(product((True, False), repeat=len(SWITCHES))))
def test_the_books_balance_whichever_effects_are_switched_off(on: tuple[bool, ...]) -> None:
    """Money and people are checked every quarter inside the run."""
    small = toy_snapshot()
    policy = {
        "ai_usage_tax": 0.1,
        "revenue_use": {"equal_payment_per_adult": 0.5, "deficit_reduction": 0.5},
    }
    scenario = toy_scenario(horizon_quarters=8, policy=policy)
    normal = run_baseline(small, scenario, toy_params(), 1, keep_spending=True)
    setup = prepare(small, scenario, toy_params(), Channels(**dict(zip(SWITCHES, on, strict=True))))
    assert simulate(setup, 1, normal.quarters)["output.industry"].shape[0] == 8


def test_switching_effects_off_without_changes_changes_nothing() -> None:
    """Job switching is left on: a few people are laid off in normal times too."""
    small, params = toy_snapshot(), toy_params()
    scenario = toy_scenario(ai=toy_scenario().ai.model_dump() | {"spread": 0.0})
    normal = run_baseline(small, scenario, params, 1, keep_spending=True)
    off = Channels(**dict.fromkeys(SWITCHES[:-1], False))
    same = simulate(prepare(small, scenario, params, off), 1, normal.quarters)
    for name in ("output.industry", "employment.total", "prices.industry", "dividends.total"):
        np.testing.assert_allclose(same[name], normal.series[name], rtol=1e-9)
