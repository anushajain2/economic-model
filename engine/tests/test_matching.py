import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from ripple_engine import matching as m
from ripple_engine.conventions import NO_INDEX, Searcher, Status
from ripple_engine.types import SparseMatrix

from tests.fixtures import records

EMPLOYED, UNEMPLOYED, OUTSIDE = Status.EMPLOYED, Status.UNEMPLOYED, Status.OUT_OF_WORKFORCE


def test_quits_take_each_industrys_normal_share() -> None:
    rng = np.random.default_rng(0)
    industry = np.repeat([0, 1], 5_000)
    persons = records.people(10_000, status=EMPLOYED, industry=industry)
    weights = rng.uniform(5, 15, 10_000)
    leaves = m.normal_churn(persons, weights, np.array([0.05, 0.1]), rng.random((2, 10_000)))
    for one, rate in enumerate((0.05, 0.1)):
        staff = weights * (industry == one)
        assert staff[leaves].sum() / staff.sum() == pytest.approx(rate, abs=15 / staff.sum())


def test_openings_follow_where_each_industry_is() -> None:
    by_state = m.openings_by_cell(
        np.array([[10.0, 0.0], [0.0, 8.0]]), np.array([[30.0, 0.0], [10.0, 5.0]])
    )
    np.testing.assert_allclose(by_state, [[7.5, 0.0], [2.5, 8.0]])


def test_no_new_work_where_ai_does_all_or_nothing() -> None:
    made = m.new_work_openings(10.0, 1.0, np.array([5.0, 5.0]), np.array([0.0, 1.0]))
    assert made.tolist() == [0.0, 0.0]


def two_jobs() -> m.SearchNetwork:
    """People in job 0 usually stay. Retraining also opens job 1."""
    size = (2, 2)
    usual = SparseMatrix(np.array([0, 1]), np.array([0, 1]), np.ones(2), size)
    return m.search_network(
        usual, SparseMatrix(np.array([0, 1]), np.array([1, 0]), np.ones(2), size)
    )


def test_retraining_opens_new_occupations() -> None:
    shares = m.search_shares(two_jobs(), np.array([[10.0, 10.0]]))[0]
    assert shares[Searcher.USUAL].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert shares[Searcher.RETRAINED].tolist() == [0.5, 0.5, 0.5, 0.5]
    assert shares[Searcher.OWN_OCCUPATION].tolist() == [1.0, 0.0, 0.0, 1.0]


# --- offers ---


def test_offers_keep_peoples_standing_and_fall_with_time_out() -> None:
    """A clerk on 120% of the local wage, moving to a job paying 80 locally."""
    persons = records.people(
        3, status=UNEMPLOYED, occupation=[0, 0, NO_INDEX], wage=[120.0, 120.0, 0.0]
    )
    offer = m.offered_pay(
        persons,
        np.array([1, 1, 0]),
        np.array([[100.0, 80.0]]),
        np.array([0, 9, 0]),
        np.array([0.0, 0.1]),
        usual_drop=0.96,
    )
    np.testing.assert_allclose(offer, [96 / 0.96, 96 * 0.9 / 0.96, 100 / 0.96])
    nowhere = m.offered_pay(
        persons,
        np.full(3, NO_INDEX),
        np.array([[100.0, 80.0]]),
        np.zeros(3, np.int64),
        np.zeros(1),
        1.0,
    )
    assert nowhere.tolist() == [0.0] * 3


def test_new_hires_join_industries_in_line_with_their_openings() -> None:
    n = 10_000
    draws = (np.arange(n) + 0.5) / n
    nobody = np.zeros(n, dtype=np.int64)
    joined = m.pick_industry(np.array([[3.0], [1.0]]), np.ones((1, 2)), nobody, nobody, draws)
    assert (joined == 0).mean() == pytest.approx(0.75)


# --- what keeps normal times normal ---


def test_steady_matching_fills_exactly_the_jobs_needed() -> None:
    seekers, openings = np.array([[100.0, 40.0]]), np.array([[60.0, 90.0]])
    accepting = np.array([[0.9, 0.5]])
    mu = m.steady_matching(seekers, openings, accepting, 40.0, 0.5)
    assert (m.hires(seekers, openings, mu, 0.5) * accepting).sum() == pytest.approx(40)
    most = m.steady_matching(seekers, openings, accepting, 1e6, 0.5)
    np.testing.assert_allclose(m.hires(seekers, openings, most, 0.5), [[60.0, 40.0]])
    assert m.steady_matching(0 * seekers, openings, accepting, 5.0, 0.5) == 0.0


def test_acceptance_is_the_share_of_offers_that_would_be_taken() -> None:
    """Two people apply for job 0. The one weighing 3 wants more than it pays."""
    persons = records.people(2, status=UNEMPLOYED, wage=[100.0, 100.0])
    network = two_jobs()
    shares = m.search_shares(network, np.array([[10.0, 10.0]]))
    rates = m.acceptance_rates(
        persons,
        np.array([0, 1]),
        np.array([1.0, 3.0]),
        np.array([0, 0]),
        network,
        shares,
        np.array([[100.0, 100.0]]),
        np.array([0.9, 1.1]),
        np.zeros(2),
        np.zeros(1),
        1.0,
    )
    assert rates.tolist() == [[0.25, 0.0]]


def test_entry_replaces_those_who_stop_looking() -> None:
    persons = records.people(5, status=[EMPLOYED, UNEMPLOYED, UNEMPLOYED, OUTSIDE, OUTSIDE])
    nobody = np.zeros(5, dtype=np.bool_)
    stops = np.array([False, False, True, False, False])
    choices = m.Choices(nobody, nobody, nobody, stops, nobody, nobody)
    weights = np.array([1.0, 1.0, 1.0, 2.0, 2.0])
    base = np.array([EMPLOYED, UNEMPLOYED, UNEMPLOYED, OUTSIDE, OUTSIDE])
    assert m.entry_chance(persons, choices, weights, base) == 0.25
    assert m.entry_chance(persons, choices, weights, np.full(5, OUTSIDE)) == 0.0


# --- choices ---


def chances(n: int, **given_chances: float) -> m.Chances:
    names = ("retrain", "move", "stop_search", "early_claim")
    partner = ("partner_more_hours", "partner_start_search")
    return m.Chances(**{name: np.full(n, given_chances.get(name, 0.0)) for name in names + partner})


def choose(persons: object, n: int, partner: bool = False, **given_chances: float) -> m.Choices:
    return m.household_choices(
        persons,  # type: ignore[arg-type]
        np.full(n, not partner),
        np.full(n, partner),
        chances(n, **given_chances),
        np.full(n, 40),
        62,
        np.ones(n, dtype=np.bool_),
        np.full(n, 520.0),
        0.0,
        np.full((4, n), 0.5),
    )


def test_each_person_makes_one_choice_at_most() -> None:
    persons = records.people(2, status=UNEMPLOYED, can_retrain=[True, False])
    choices = choose(persons, 2, retrain=1.0, move=1.0, stop_search=1.0)
    assert choices.retrains.tolist() == [True, False]  # only where jobs nearby are scarce
    assert choices.moves.tolist() == [False, True]
    assert not choices.stops.any()


def test_partners_work_more_or_start_looking() -> None:
    persons = records.people(
        4, status=[EMPLOYED, EMPLOYED, OUTSIDE, OUTSIDE], hours=[260.0, 520.0, 0.0, 0.0]
    )
    persons = m.replace(persons, occupation=np.array([0, 0, 0, NO_INDEX]))
    choices = choose(persons, 4, partner=True, partner_more_hours=1.0, partner_start_search=1.0)
    assert choices.more_hours.tolist() == [True, False, False, False]
    assert choices.starts.tolist() == [False, False, True, False]


def test_choices_change_records() -> None:
    persons = records.people(
        5,
        status=[UNEMPLOYED, UNEMPLOYED, UNEMPLOYED, EMPLOYED, OUTSIDE],
        wage=1_000.0,
        pay_before=1_000.0,
        hours=260.0,
        quarters_out=3,
    )
    one = np.eye(5, dtype=np.bool_)
    choices = m.Choices(one[0], one[1], np.zeros(5, np.bool_), one[2], one[3], one[4])
    after = m.apply_choices(
        persons, choices, np.array([0, 0, 1, 0, 0]), np.full(5, 900.0), 4, np.full(5, 520.0)
    )
    assert after.status.tolist() == [
        Status.RETIRED,
        Status.RETRAINING,
        OUTSIDE,
        EMPLOYED,
        UNEMPLOYED,
    ]
    assert after.pension.tolist() == [900.0, 0.0, 0.0, 0.0, 0.0]
    assert after.retraining_left.tolist() == [0, 4, 0, 0, 0]
    assert after.wage.tolist() == [1_000.0, 1_000.0, 1_000.0, 2_000.0, 1_000.0]
    assert after.quarters_out.tolist() == [3, 3, 3, 3, 0]
    assert after.longer_hours.tolist() == [False, False, False, True, False]


@given(st.floats(0, 0.999))
def test_movers_never_pick_their_own_state_or_one_without_openings(draw: float) -> None:
    goes = m.choose_state(
        np.array([0]),
        np.array([0]),
        np.array([[9.0], [2.0], [0.0]]),
        np.ones((3, 1)),
        np.ones(3),
        np.array([draw]),
    )
    assert goes[0] == 1


def test_movers_stay_if_there_is_nowhere_to_go() -> None:
    goes = m.choose_state(
        np.array([0]),
        np.array([0]),
        np.array([[9.0], [0.0]]),
        np.ones((2, 1)),
        np.ones(2),
        np.array([0.4]),
    )
    assert goes[0] == 0
