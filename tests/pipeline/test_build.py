"""The whole build on an invented country, then a run of the engine on the result."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ripple_engine.conventions import FinalDemand, Level, Status, Tenure, ValueAdded
from ripple_engine.types import array_specs

from pipeline import __main__ as steps
from pipeline import build as bd
from pipeline.crosswalks.spending import categories
from pipeline.download import folder_of
from pipeline.laws import read_laws
from pipeline.parse import load
from pipeline.population.package import compare_savings
from pipeline.reconcile_report import CrossCheckError
from pipeline.registry import load_registry, values_at
from pipeline.sources import get_source
from tests.fixtures import country
from tests.pipeline.test_laws import toy_files, write

TABLES = country.tables()
PARAMS = {
    "dividends.foreign_share": 0.18 / (0.18 + 0.9 * 0.82 + 1),
    "tax.corporate_rate": 0.21,
    "adoption.ready_small": 0.5,
    "adoption.ready_medium": 0.8,
    "adoption.ready_large": 1.0,
}
LESS_READY = PARAMS | {"adoption.ready_small": 0.3, "adoption.ready_medium": 0.7}
MORE_READY = PARAMS | {"adoption.ready_small": 0.6, "adoption.ready_medium": 0.9}


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> bd.BaseYearData:
    return build(tmp_path_factory.mktemp("laws"))


def build(folder: Path, seed: int = 1, **changes: pd.DataFrame) -> bd.BaseYearData:
    laws = read_laws(write(folder, toy_files()))
    return bd.build_base(
        TABLES | changes, laws, country.STATES, PARAMS, seed, size=900,
        industries=country.INDUSTRIES, reports=folder / "reports", low=LESS_READY,
        high=MORE_READY,
    )  # fmt: skip


def test_people_fill_exactly_the_jobs_there_are(base: bd.BaseYearData) -> None:
    people, weight = base.households, base.households.hh_weight
    working = people.p_status == Status.EMPLOYED
    each = weight[people.p_household]
    jobs = np.bincount(people.p_industry[working], weights=each[working], minlength=5)
    np.testing.assert_allclose(jobs, base.labour.emp.sum(axis=1), rtol=1e-7)
    survey = TABLES["survey_adults"]
    workers = survey.loc[survey["status"] == 0, "person_weight"].sum()
    assert base.labour.emp.sum() == pytest.approx(workers)
    by_occupation = np.bincount(people.p_occupation[working], weights=each[working], minlength=3)
    np.testing.assert_allclose(by_occupation, base.labour.emp.sum(axis=0), rtol=1e-7)
    paid = np.bincount(
        people.p_industry[working], weights=(each * people.p_wage)[working], minlength=5
    )
    np.testing.assert_allclose(paid, base.economy.va[:, ValueAdded.COMPENSATION], rtol=1e-9)
    np.testing.assert_allclose((base.labour.emp * base.labour.wage).sum(axis=1), paid, rtol=1e-9)
    states = np.bincount(people.hh_state, weights=weight)
    homes = TABLES["survey_homes"].groupby("state")["weight"].sum()
    np.testing.assert_allclose(states, homes.loc[list(country.STATES)], rtol=1e-7)
    np.testing.assert_allclose(base.labour.emp_state.sum(axis=0), base.labour.emp.sum(axis=1))


def test_household_dollars_add_up_to_the_national_accounts(base: bd.BaseYearData) -> None:
    data = base.households
    total = data.hh_housing_cost + data.hh_committed_other + data.hh_flexible_budget
    spending = data.hh_weight @ (total[:, None] * data.hh_budget_shares)
    bridge = TABLES["spending_bridge"].groupby("category")["producers"].sum()
    found = dict(zip(categories(), spending, strict=True))
    assert found["housing"] == pytest.approx(bridge["Housing and utilities"])
    assert found["fuel"] == pytest.approx(bridge["Gasoline and other energy goods"])
    services = found["phone_internet_childcare"] + found["household_services"]
    charities = "Final consumption expenditures of nonprofit institutions serving households"
    named = bridge[bridge.index.str.startswith((charities, "Other services"))]
    assert services == pytest.approx(named.sum())
    assert spending.sum() == pytest.approx(bridge.sum())
    by_industry = spending @ base.bridge.pce_to_industry
    np.testing.assert_allclose(
        by_industry, base.economy.final_demand[:, FinalDemand.CONSUMPTION], rtol=1e-9, atol=1e-3
    )
    accounts = TABLES["national_accounts"].query("year == 2023").set_index("series")["value"]
    # Tax credits paid out are left to the tax rules, and unemployment benefit to the claims.
    benefits = accounts["A063RC"] - accounts["W811RC"] - accounts["W825RC"]
    assert data.hh_weight @ data.hh_public_income == pytest.approx(benefits)
    assert 0 < base.labour.ui_take_up[0] <= 1
    claiming = (data.p_ui_weeks > 0) & (data.p_status == Status.UNEMPLOYED)
    assert claiming.any() and (data.p_ui_weeks[data.p_status == Status.EMPLOYED] == 0).all()
    assert data.hh_weight @ data.hh_social_security == pytest.approx(accounts["W823RC"])
    abroad = accounts["B1447C"] - (accounts["A449RC"] - accounts["B3376C"]) * 0.9
    paid = accounts[["B1138C", "W155RC"]].sum() + abroad
    pensions = country.PENSION * (data.p_age >= 67)
    reported = data.hh_weight[data.p_household] @ pensions
    banking = accounts["DIMPRC"]
    assert data.hh_weight @ data.hh_private_income == pytest.approx(paid + reported + banking)
    untaxed = data.hh_private_income - data.hh_private_taxed - data.hh_private_dividends
    assert (untaxed >= -1e-9).all()
    assert (untaxed > 1).any()
    working = data.p_status == Status.EMPLOYED
    pay = np.bincount(data.p_household, weights=data.p_wage * working)
    added = data.hh_weight @ (data.hh_plan_employer * pay)
    assert added == pytest.approx(accounts["Y203RC"])
    assert data.hh_weight @ data.hh_equity_share == pytest.approx(1.0)
    assert data.hh_weight @ data.hh_other_means == pytest.approx(0, abs=1)
    assert (data.hh_other_means != 0).any()
    renters = data.hh_tenure == Tenure.RENT
    assert not data.hh_own_rent[renters].any()
    assert (data.hh_own_rent[~renters] > 0).any()
    assert (data.hh_liquid_savings >= 0).all()


def test_pay_is_local_and_benefits_follow_the_law(base: bd.BaseYearData) -> None:
    wages = base.labour.wage_state
    np.testing.assert_allclose(wages[0] / wages[1], 1.2)
    people = base.households
    working = people.p_status == Status.EMPLOYED
    weight, state = people.hh_weight[people.p_household], people.hh_state[people.p_household]
    listed = wages[state, np.maximum(people.p_occupation, 0)]
    for job in range(len(country.JOBS)):
        here = working & (people.p_occupation == job)
        assert weight[here] @ listed[here] == pytest.approx(weight[here] @ people.p_wage[here])
    outside = people.p_status == Status.OUT_OF_WORKFORCE
    assert 0 < (people.p_occupation[outside] >= 0).mean() < 1  # only those who worked lately
    back = outside & (people.p_occupation >= 0)
    np.testing.assert_allclose(people.p_wage[back], listed[back])
    assert (people.p_ui_weekly[working] > 0).all()
    claiming = people.p_ui_weeks > 0
    assert not people.p_ui_weekly[~working & ~claiming].any()
    assert (people.p_status[claiming] == Status.UNEMPLOYED).all()
    looking = people.p_status == Status.UNEMPLOYED
    assert (people.p_quarters_out[looking] >= 1).all()
    assert not people.p_quarters_out[~looking].any()


def test_other_parts_of_the_base_year(base: bd.BaseYearData) -> None:
    assert base.occupations == country.JOBS
    assert base.occupation_groups == ("11", "25", "47")
    assert base.occupation_titles[1] == "Teachers"
    np.testing.assert_allclose(base.labour.quit_rate, 0.06)
    np.testing.assert_allclose(base.labour.leave_rate, 1 - (1 - 0.01) ** 3)
    # Companies pay the federal and state corporate tax of the national accounts.
    accounts = TABLES["national_accounts"].query("year == 2023").set_index("series")["value"]
    surplus, economy = base.economy.va[:, 1], base.economy
    assert 0.21 * economy.corporate_share @ surplus == pytest.approx(accounts["B075RC"])
    assert economy.state_corporate_tax @ surplus == pytest.approx(accounts["B102RC"])
    np.testing.assert_allclose(base.rules.price_parities, [[1.12] * 3, [0.92] * 3])
    np.testing.assert_allclose(
        base.kappa[0],
        [0.5 * 0.3 + 0.3 * 0.7 + 0.2, 0.5 * 0.5 + 0.3 * 0.8 + 0.2, 0.5 * 0.6 + 0.3 * 0.9 + 0.2],
    )
    assert base.kappa[4].tolist() == [1.0] * 3
    np.testing.assert_allclose(base.adoption_today, [0.02, 0.06, 0.04, 0.04, 0.04])
    # 18% of dividends go abroad. Retirement plans get 10% of the other 82%, and owners of
    # businesses get as much as all dividends, none of it abroad.
    assert base.foreign_share == pytest.approx(0.18 / (0.18 + 0.9 * 0.82 + 1))
    assert base.bridge.category_group.size == len(categories())
    assert "Value added against GDP" in base.report
    assert "(failed)" not in base.report
    np.testing.assert_allclose(base.labour.cash_share, 1 / country.BENEFITS)


def test_parameters_at_the_ends_of_their_ranges() -> None:
    registry = load_registry(Path(__file__).parents[2] / "params" / "registry.yaml")
    low, central, high = (values_at(registry, level) for level in Level)
    name, fixed = "adoption.ready_small", "uncertainty.saving_link"
    assert [one[name] for one in (low, central, high)] == [0.4, 0.6, 0.8]
    assert low[fixed] == central[fixed] == high[fixed]


def test_building_twice_gives_the_same_arrays(base: bd.BaseYearData, tmp_path: Path) -> None:
    again, other = build(tmp_path / "a"), build(tmp_path / "b", seed=2)
    for name in array_specs(type(base.households)):
        before, after = getattr(base.households, name), getattr(again.households, name)
        assert before.tobytes() == after.tobytes(), name
    assert other.households.p_wage.tobytes() != base.households.p_wage.tobytes()


def test_sources_that_disagree_stop_the_build(tmp_path: Path) -> None:
    accounts = TABLES["national_accounts"].copy()
    accounts.loc[accounts["series"] == "A191RC", "value"] *= 1.02
    with pytest.raises(CrossCheckError, match="GDP"):
        build(tmp_path, national_accounts=accounts)


def test_savings_are_compared_with_another_survey(base: bd.BaseYearData) -> None:
    data = base.households
    region = np.ones(data.hh_weight.size, dtype=np.int64)
    same = pd.DataFrame(
        {
            "weight": data.hh_weight,
            "kind": data.hh_kind,
            "region": 1,
            "income": data.hh_income_fifth.astype(float),
            "savings": data.hh_liquid_savings,
        }
    )
    gaps = compare_savings(data, region, same)
    assert set(gaps["group"]) == {"kind", "fifth", "region"}
    assert not gaps.loc[gaps["group"] != "fifth", "large"].any()
    assert compare_savings(data, region, same.assign(savings=same["savings"] * 1.5))["large"].all()


def test_the_corporate_rate_must_match_the_law(tmp_path: Path) -> None:
    laws = read_laws(write(tmp_path, toy_files()))
    assert bd.corporate_rate(laws, 0.21) == 0.21
    with pytest.raises(ValueError, match="corporate tax rate"):
        bd.corporate_rate(laws, 0.28)


def test_steps_say_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(steps, "RAW", tmp_path)
    assert steps.main(["parse"]) == 1
    assert "census_acs_pums isn't downloaded" in capsys.readouterr().out
    monkeypatch.setattr(steps, "RULES", tmp_path)
    assert steps.main(["build"]) == 1
    assert "law files still to fill in" in capsys.readouterr().out


def test_files_are_read_from_where_they_were_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three lists of monthly numbers come from one publisher in one layout."""
    monkeypatch.setattr(steps, "RAW", tmp_path / "raw")
    monkeypatch.setattr(steps, "TIDY", tmp_path / "tidy")
    for source, name, series in (
        ("bls_ces", "ce.data.0.AllCESSeries", "CEU7072200001"),
        ("bls_cpi", "cu.data.0.Current", "CUUR0000SA0"),
        ("bls_ppi", "pc.data.0.Current", "PCU324110324110"),
    ):
        folder = folder_of(get_source(source), tmp_path / "raw")
        folder.mkdir(parents=True)
        (folder / name).write_text(
            f"series_id\tyear\tperiod\tvalue\tfootnote_codes\n{series}\t2023\tM01\t7.5\t\n"
        )
    (folder_of(get_source("bls_ces"), tmp_path / "raw") / "ce.industry").write_text(
        "industry_code\tnaics_code\tindustry_name\n70722000\t722\tFood services\n"
    )
    steps.main(["parse"])
    tables = load(tmp_path / "tidy")
    assert {name: table.iloc[:, 0].tolist() for name, table in tables.items()} == {
        "monthly_jobs": ["722"],
        "consumer_prices": ["CUUR0000SA0"],
        "producer_prices": ["PCU324110324110"],
    }


def test_savings_and_debts_are_in_base_year_dollars(base: bd.BaseYearData) -> None:
    """Everyone's survey debt payment is $300, and prices rose 4% since."""
    data = base.households
    cards = 300 * 1.04
    np.testing.assert_allclose(data.hh_min_debt_payment[data.hh_tenure == Tenure.RENT], cards)
    assert (data.hh_min_debt_payment >= cards - 1e-9).all()
    dear = data.hh_min_debt_payment > cards + 1
    assert dear.any()  # owners whose home costs more than renting one like it
    assert not data.hh_own_rent[dear].any()


def test_rural_prices_are_their_own() -> None:
    table = pd.DataFrame(
        {
            "state": ["06", "06", "39"],
            "metropolitan": [True, False, False],
            "index": [1.1, 0.9, 0.8],
        }
    )
    levels = bd.price_levels(table, ["39", "06"])
    np.testing.assert_allclose(levels, [[0.8, 0.8, 0.8], [1.1, 1.1, 0.9]])


def test_states_need_a_price_level() -> None:
    with pytest.raises(ValueError, match="no price level for 11"):
        bd.price_levels(TABLES["price_parities"], ["06", "11"])


def test_one_problem_source_does_not_stop_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def read(source: str, folder: Path) -> dict[str, pd.DataFrame]:
        if source == "census_btos":
            raise ValueError("no answers")
        return {"table": pd.DataFrame({"a": [1]})}

    monkeypatch.setattr(steps, "saved_files", lambda source, cache: tmp_path)
    monkeypatch.setattr(steps, "TIDY", tmp_path / "tidy")
    monkeypatch.setattr(steps, "parse_source", read)
    assert steps.main(["parse"]) == 1
    said = capsys.readouterr().out
    assert "problem  census_btos: no answers" in said
    assert "tidied   onet_db" in said
    monkeypatch.setattr(steps, "parse_source", lambda source, folder: read("onet_db", folder))
    assert steps.main(["parse"]) == 0


def test_ai_use_of_sectors_with_one_code_for_several() -> None:
    """The survey calls all factories 31, shops 44 and transport 48. Others get everyone's share."""
    table = pd.DataFrame({"sector": ["31", "44", "48", "all"], "share": [0.1, 0.2, 0.3, 0.04]})
    codes = ["311FT", "331", "445", "4A0", "484", "493", "22", "GFGD"]
    assert bd.ai_use(table, codes).tolist() == [0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.04, 0.04]
