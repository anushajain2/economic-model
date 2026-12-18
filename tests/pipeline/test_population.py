"""Sampling, matching, re-weighting and budgets, on made-up households."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ripple_engine.conventions import Status, Tenure

from pipeline.crosswalks.spending import accounts_names, categories
from pipeline.population import budgets as b
from pipeline.population import rake as r
from pipeline.population import sample as s
from pipeline.population.match import MatchKeys, match_donors
from pipeline.population.package import Jobs, settle_jobs, workers_by_job
from pipeline.population.rules_apply import ClaimError, benefit_if_laid_off, starting_claims
from tests.fixtures.country import people
from tests.fixtures.toy import law

HOMES, ADULTS = people()


# --- sampling ---


def test_income_fifths_split_households_evenly() -> None:
    income = pd.Series(np.arange(1000.0))
    fifth = s.income_fifths(income, pd.Series(np.ones(1000)))
    assert np.bincount(fifth).tolist() == [0, 200, 200, 200, 200, 200]
    weight = pd.Series([4.0, 1.0, 1.0, 1.0, 1.0])
    assert s.income_fifths(pd.Series([1.0, 2, 3, 4, 5]), weight).tolist() == [2, 3, 4, 5, 5]


def test_the_sample_keeps_every_group_and_its_weight() -> None:
    drawn = s.draw_sample(HOMES, 800, np.random.default_rng(1))
    full = HOMES.assign(fifth=s.income_fifths(HOMES["income"], HOMES["weight"]))
    before = full.groupby(s.STRATA)["weight"].agg(["sum", "size"])
    after = drawn.groupby(s.STRATA)["weight"].agg(["sum", "size"])
    assert after.index.equals(before.index)
    np.testing.assert_allclose(after["sum"], before["sum"])
    assert (after["size"] >= np.minimum(before["size"], s.FEWEST)).all()
    assert len(drawn) < 1_700
    again = s.draw_sample(HOMES, 800, np.random.default_rng(1))
    pd.testing.assert_frame_equal(drawn, again)


def test_large_weights_are_drawn_more_often() -> None:
    homes = HOMES.iloc[:1].loc[lambda t: t.index.repeat(400)].reset_index(drop=True)
    homes["weight"] = np.where(np.arange(400) < 200, 3.0, 1.0)
    homes["home"] = np.arange(400).astype(str)
    drawn = s.draw_sample(homes, 100, np.random.default_rng(2))
    assert (drawn["home"].astype(int) < 200).mean() == pytest.approx(0.75, abs=0.02)


def test_adults_follow_their_household() -> None:
    drawn = s.draw_sample(HOMES, 500, np.random.default_rng(3))
    adults = s.adults_of(drawn, ADULTS)
    assert "home" not in adults  # the survey's own numbers are gone
    assert adults["household"].is_monotonic_increasing
    assert set(adults["household"]) == set(range(len(drawn)))
    sizes = ADULTS.groupby("home").size()
    expected = drawn["home"].map(sizes).to_numpy()
    np.testing.assert_array_equal(adults.groupby("household").size(), expected)


# --- matching ---


def donor_homes(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "kind": rng.integers(0, 3, n),
            "tenure": rng.integers(0, 2, n),
            "level": rng.random(n),
            "age": rng.integers(20, 90, n).astype(float),
            "weight": rng.random(n) + 0.1,
        }
    )


KEYS = MatchKeys(("kind", "tenure"), ("level", "age"))


def test_matches_share_kind_and_tenure_and_repeat() -> None:
    donors, homes = donor_homes(3_000, 1), donor_homes(500, 2)
    found = match_donors(homes, donors, KEYS, 10, np.random.default_rng(4))
    again = match_donors(homes, donors, KEYS, 10, np.random.default_rng(4))
    np.testing.assert_array_equal(found, again)
    for name in KEYS.exact:
        np.testing.assert_array_equal(donors[name].to_numpy()[found], homes[name])
    assert np.abs(donors["level"].to_numpy()[found] - homes["level"]).mean() < 0.06


def test_the_nearest_donors_are_chosen_by_weight() -> None:
    donors = pd.DataFrame(
        {"kind": 0, "level": [0.1, 0.2, 0.3, 0.9], "weight": [1.0, 0.0, 3.0, 100.0]}
    )
    homes = pd.DataFrame({"kind": 0, "level": np.full(4_000, 0.2)})
    keys = MatchKeys(("kind",), ("level",))
    found = match_donors(homes, donors, keys, 3, np.random.default_rng(0))
    share = np.bincount(found, minlength=4) / 4_000
    np.testing.assert_allclose(share, [0.25, 0, 0.75, 0], atol=0.03)


def test_a_kind_nobody_can_donate_to_is_an_error() -> None:
    donors = donor_homes(50, 1).query("kind != 2")
    with pytest.raises(ValueError, match=r"no donor has \{'kind': 2"):
        match_donors(donor_homes(50, 2), donors, KEYS, 5, np.random.default_rng(0))


# --- re-weighting ---


def two_margins(target: list[float], workers: list[float]) -> list[r.Margin]:
    """Four homes in two states; the last has two workers, in different jobs."""
    return [
        r.Margin("homes", np.arange(4), np.array([0, 0, 1, 1]), np.ones(4), np.array(target)),
        r.Margin(
            "workers", np.array([0, 1, 2, 3, 3]), np.array([0, 1, 0, 0, 1]), np.ones(5),
            np.array(workers),
        ),
    ]  # fmt: skip


def test_weights_meet_every_total() -> None:
    result = r.rake(np.full(4, 10.0), two_margins([24.0, 18.0], [30.0, 24.0]))
    w = result.weights
    assert w[0] + w[1] == pytest.approx(24)
    assert w[2] + w[3] == pytest.approx(18)
    assert w[0] + w[2] + w[3] == pytest.approx(30)
    assert w[1] + w[3] == pytest.approx(24)
    assert result.max_gap <= 1e-8
    assert ((w >= 2.5) & (w <= 40)).all()


def test_weights_that_already_fit_stay() -> None:
    result = r.rake(np.full(4, 10.0), two_margins([20.0, 20.0], [30.0, 20.0]))
    np.testing.assert_allclose(result.weights, 10)
    assert result.iterations == 0


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**32))
def test_reachable_totals_are_always_met(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 300
    start = rng.uniform(5, 15, n)
    truth = start * rng.uniform(0.6, 1.6, n)
    margins = []
    for name in ("a", "b"):
        home, cell = rng.integers(0, n, 400), rng.integers(0, 6, 400)
        goal = np.bincount(cell, weights=truth[home], minlength=6).astype(np.float64)
        margins.append(r.Margin(name, home, cell, np.ones(400), goal))
    result = r.rake(start, margins)
    for margin in margins:
        reached = np.bincount(margin.cell, weights=result.weights[margin.home], minlength=6)
        np.testing.assert_allclose(reached, margin.target, rtol=2e-8)
    assert (result.weights / start >= 0.25 - 1e-12).all()
    assert (result.weights / start <= 4 + 1e-12).all()


def test_an_impossible_total_is_named() -> None:
    with pytest.raises(r.RakeError, match="homes"):
        r.rake(np.full(4, 10.0), two_margins([100.0, 20.0], [30.0, 20.0]))
    with pytest.raises(r.RakeError, match="away from its total"):
        r.rake(np.full(4, 10.0), two_margins([20.0, 20.0], [38.0, 38.0]))
    margins = two_margins([20.0, 20.0], [30.0, 20.0])
    lonely = replace(margins[0], target=np.array([20.0, 20.0, 5.0]))
    with pytest.raises(r.RakeError, match=r"homes \(cell 2\): no records"):
        r.rake(np.full(4, 10.0), [lonely, margins[1]])


# --- budgets ---

NAMES = list(categories())
K = len(NAMES)


def homes(**changes: object) -> pd.DataFrame:
    given = {
        "tenure": [Tenure.RENT, Tenure.OWN_OUTRIGHT, Tenure.OWN_MORTGAGE],
        "housing_cost": [3_000.0, 1_000.0, 9_000.0],
        "home_value": [0.0, 400_000.0, 400_000.0],
    }
    return pd.DataFrame(given | changes)


def test_owned_homes_count_as_if_they_were_rented() -> None:
    """National housing of 3 x 3,000 + 14,000 leaves 14,000 for two $400,000 homes of weight 1."""
    weights = np.array([3.0, 1.0, 1.0])
    spending, own, debt = b.housing_costs(homes(), weights, 23_000.0)
    assert spending.tolist() == [3_000, 7_000, 7_000]
    assert own.tolist() == [0, 6_000, 0]
    assert debt.tolist() == [0, 0, 2_000]
    np.testing.assert_allclose(spending - own + debt, homes()["housing_cost"])
    with pytest.raises(ValueError, match="rents alone"):
        b.housing_costs(homes(), weights, 9_000.0)


def national_bridge() -> pd.DataFrame:
    """$50,000 on every line of the national accounts."""
    lines = sorted({line for group in accounts_names().values() for line in group})
    margins = {"transport": 0.0, "wholesale": 0.0, "retail": 0.0}
    return pd.DataFrame({"category": lines, "producers": 50_000.0} | margins)


def test_spending_adds_up_to_the_national_accounts() -> None:
    weights = np.array([3.0, 1.0, 1.0])
    bridge = national_bridge()
    donors = pd.DataFrame(np.arange(1.0, 2 * K + 1).reshape(2, K), columns=NAMES)
    donors["medicines"] = [1.0, 2.0]
    care = b.HealthCare(covered=np.array([0.0, 2_000.0, 0.0]), medicines=25_000.0)
    level = np.array([1.0, 1.2, 1.0])
    built = b.build_budgets(
        donors, np.array([0, 0, 1]), homes(), weights, level, care, np.zeros(3), bridge
    )
    total = dict(zip(NAMES, weights @ built.spending, strict=True))
    assert total["clothing"] == pytest.approx(50_000)
    assert total["other_goods"] == pytest.approx(100_000)  # two lines of the accounts
    phone, services = total["phone_internet_childcare"], total["household_services"]
    assert phone + services == pytest.approx(100_000)  # one line shared and one of its own
    assert sum(total.values()) == pytest.approx(bridge["producers"].sum())
    clothing = NAMES.index("clothing")
    assert built.spending[1, clothing] == pytest.approx(1.2 * built.spending[0, clothing])
    # Two thirds of health care is in its own category, and a third is medicines.
    medical = built.spending[:, NAMES.index("medical_care")]
    assert medical[1] - 2_000 * 50 / 75 == pytest.approx(1.2 * medical[0])
    supplies = built.spending[:, NAMES.index("other_goods")] - medical / 2
    assert weights @ supplies == pytest.approx(75_000)
    groceries = built.spending[:, NAMES.index("groceries")]
    np.testing.assert_allclose(supplies / groceries, supplies[0] / groceries[0])
    housing, committed, flexible = built.parts()
    np.testing.assert_allclose(housing + committed + flexible, built.spending.sum(axis=1))
    np.testing.assert_allclose(housing, built.spending[:, 0])
    np.testing.assert_allclose(committed, built.spending[:, 1:3].sum(axis=1))
    too_much = replace(care, covered=99 * care.covered)
    with pytest.raises(ValueError, match=r"nothing is left .* medical_care"):
        b.build_budgets(
            donors, np.array([0, 0, 1]), homes(), weights, level, too_much, np.zeros(3), bridge
        )


def test_free_bank_services_go_to_those_with_savings() -> None:
    """They are part of the national total, so everyone's insurance shrinks to make room."""
    donors = pd.DataFrame(np.arange(1.0, 2 * K + 1).reshape(2, K), columns=NAMES)
    donors["medicines"] = [1.0, 2.0]
    weights, level = np.full(3, 10.0), np.ones(3)
    care = b.HealthCare(np.zeros(3), 10_000.0)
    given = np.array([0.0, 300.0, 100.0])
    place = np.array([0, 0, 1])
    plain, banked = (
        b.build_budgets(donors, place, homes(), weights, level, care, free, national_bridge())
        for free in (np.zeros(3), given)
    )
    insurance = NAMES.index("insurance")
    before, after = plain.spending[:, insurance], banked.spending[:, insurance]
    assert weights @ after == pytest.approx(weights @ before)
    np.testing.assert_allclose(after - given, before * (1 - 4_000 / (weights @ before)))
    with pytest.raises(ValueError, match="free bank services"):
        b.build_budgets(
            donors, place, homes(), weights, level, care, 1e6 * given, national_bridge()
        )


def test_a_shared_line_is_split_by_reported_spending() -> None:
    """Phones and household services share "Other services"; charities belong to services only."""
    phone, services = NAMES.index("phone_internet_childcare"), NAMES.index("household_services")
    reported = np.ones(K)
    reported[phone] = 3.0
    total = b.national_spending(national_bridge(), reported)
    assert total[phone] == pytest.approx(0.75 * 50_000)
    assert total[services] == pytest.approx(1.25 * 50_000)


def test_spending_lines_become_categories() -> None:
    lines = pd.DataFrame(
        {
            "record": ["a", "a", "a", "b", "b", "b"],
            "weight": [2.0, 2.0, 2.0, 1.0, 1.0, 1.0],
            "line": ["FDHOME", "ALCBEV", "CARTKU", "FDHOME", "PREDRG", "TOBACC"],
            "amount": [100.0, 20.0, -500.0, 70.0, 30.0, 5.0],
        }
    )
    table = b.donor_table(lines).set_index("record")
    assert table.loc["a", "groceries"] == 120
    assert table.loc["a", "vehicles"] == 0
    assert table.loc["b", "groceries"] == 70
    assert table["medicines"].to_dict() == {"a": 0, "b": 30}
    assert table.loc["b", "other_goods"] == 35
    assert set(NAMES) <= set(table.columns)


# --- jobs ---


def test_surplus_workers_move_to_the_industries_that_are_short() -> None:
    """Company records say 100 managers at head offices and 100 in factories. In the survey
    everyone names the factory. Half of them move, and keep their kind of work."""
    jobs = Jobs(
        industries=("333", "55"),
        occupations=("11-1011", "11-2021", "51-1011"),
        states=("06",),
        emp=np.array([[100.0, 0.0, 300.0], [0.0, 100.0, 0.0]]),
        wage_state=np.ones((1, 3)),
        cash_share=np.ones(2),
        compensation=np.ones(2),
        job_losers=np.zeros(2),
    )
    managers, makers = 4000, 1000
    occupation = np.repeat([0, 2, 0], [managers, makers, 1])
    industry = np.zeros(managers + makers + 1, dtype=np.int64)
    working = np.arange(industry.size) < managers + makers  # the last one is out of work
    where, what = settle_jobs(
        industry, occupation, working, np.full(industry.size, 2.0), jobs, np.random.default_rng(0)
    )
    moved = where == 1
    assert moved[:managers].mean() == pytest.approx(0.5, abs=0.03)
    assert not moved[managers:].any()
    assert set(what[moved]) == {1}  # head offices have no chief executives in the records
    np.testing.assert_array_equal(what[~moved], occupation[~moved])


def test_nobody_moves_when_the_survey_agrees() -> None:
    """Only the mix within a kind of work counts. Its total is left to the weights."""
    jobs = Jobs(
        industries=("333", "55"), occupations=("11-1011", "51-1011"), states=("06",),
        emp=np.array([[10.0, 30.0], [30.0, 0.0]]), wage_state=np.ones((1, 2)),
        cash_share=np.ones(2), compensation=np.ones(2), job_losers=np.zeros(2),
    )  # fmt: skip
    industry, occupation = np.array([0, 1, 1, 1, 0]), np.array([0, 0, 0, 0, 1])
    where, what = settle_jobs(
        industry, occupation, np.ones(5, dtype=bool), np.ones(5), jobs, np.random.default_rng(0)
    )
    assert where.tolist() == industry.tolist()
    assert what.tolist() == occupation.tolist()


def test_workers_have_totals_by_industry_and_by_sector_and_occupation_group() -> None:
    """Car makers and machine makers share a sector. Its two managers are too few to stand alone."""
    jobs = Jobs(
        industries=("333", "3361MV"),
        occupations=("11-1011", "51-1011", "51-2099"),
        states=("06",),
        emp=np.array([[5.0, 60.0, 35.0], [5.0, 20.0, 75.0]]),
        wage_state=np.ones((1, 3)),
        cash_share=np.ones(2),
        compensation=np.ones(2),
        job_losers=np.zeros(2),
    )
    n = 102
    status = np.full(n, Status.EMPLOYED)
    status[-1] = Status.RETIRED
    occupation = np.where(np.arange(n) < 2, 0, 1 + np.arange(n) % 2)
    industry = np.arange(n) // 2 % 2
    by_industry, by_group = workers_by_job(np.arange(n), status, industry, occupation, jobs)
    assert by_industry.target.tolist() == [100, 100]
    np.testing.assert_array_equal(by_industry.cell, industry[:-1])
    assert sorted(by_group.target[by_group.target > 0]) == [10, 190]
    assert by_group.home.size == n - 1
    assert np.unique(by_group.cell).size == 2


# --- rules ---


def test_people_out_of_work_already_claiming() -> None:
    """Take-up makes the first quarter's benefit what was paid; the rest of a claim is the
    state's weeks less those already looked for.

    Two job-seekers of weight 10 at $400 a week, half of whom lost their job like them, and
    one worker. A state gives 26 weeks; job losers have looked 4 weeks (3 in 4) or 30 (1 in
    4), so a claim pays 13 weeks in 3 cases in 4. If all claimed: 2 x 10 x 0.5 x 400 x 9.75
    = 39,000. $19,500 was paid, so half claim.
    """
    out = np.array([True, True, False])
    weekly, weeks = np.full(3, 400.0), np.full(3, 26)
    spells = (np.array([4, 30]), np.array([3.0, 1.0]))
    draws = np.array([[0.1, 0.9, 0.0], [0.5, 0.5, 0.5]])
    found = starting_claims(
        out, np.full(3, 0.5), weekly, weeks, spells, np.full(3, 10.0), 19_500.0, draws
    )
    assert found.take_up == pytest.approx(0.5)
    assert found.weeks.tolist() == [22, 0, 0]  # 0.1 < 0.25 claims; 0.9 doesn't
    assert found.weekly.tolist() == [400.0, 0.0, 400.0]  # the worker could claim if laid off
    with pytest.raises(ClaimError, match="every job loser"):
        starting_claims(out, np.full(3, 0.5), weekly, weeks, spells, np.full(3, 10.0), 4e4, draws)


def test_unemployment_benefit_if_laid_off() -> None:
    """Half of weekly pay up to the toy law's limits; only for people with a job to lose."""
    pay, state = np.array([6_500.0, 6_500.0, 0.0]), np.zeros(3, dtype=np.int64)
    status = np.array([Status.EMPLOYED, Status.RETIRED, Status.EMPLOYED])
    found = benefit_if_laid_off(pay, state, status, law.FULL)
    rules = law.FULL
    expected = np.clip(500 * rules.ui_share[0], rules.ui_min[0], rules.ui_max[0])
    assert found.tolist() == [pytest.approx(expected), 0, 0]
