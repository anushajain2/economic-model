"""What each industry is told, and how its answers become shares."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from ripple_engine.conventions import CompanyChoice, Level

from behaviour.company import (
    CUSTOMERS,
    CompanyAnswer,
    company_table,
    concentration,
    industry_facts,
    nudge_prices,
    odd_signs,
    pass_through,
    reason_company,
    told,
)
from behaviour.reason import Reasoned
from pipeline.build import BaseYearData
from tests.behaviour.answers import company
from tests.fixtures.fake_ai import FakeAI, gives
from tests.pipeline.test_release import built, exposure

FREED = [CompanyChoice.LAYOFFS, CompanyChoice.FREEZES, CompanyChoice.REDEPLOYMENT]
SAVED = [CompanyChoice.PRICES, CompanyChoice.RAISES, CompanyChoice.INVESTMENT]


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> BaseYearData:
    return built(tmp_path_factory.mktemp("laws"))


def tables(base: BaseYearData) -> dict[str, pd.DataFrame]:
    ratings = [
        (f"{job}.00", CUSTOMERS, 1.0 + 2 * place) for place, job in enumerate(base.occupations)
    ]
    return {
        "work_context": pd.DataFrame(ratings, columns=["onet_occupation", "element", "value"]),
        "company_sizes": pd.DataFrame(
            {"industry": ["23"] * 3, "size": ["small", "medium", "large"], "jobs": [50.0, 30, 20]}
        ),
        "concentration": pd.DataFrame(
            {"industry": ["23", "236", "238"], "top_four_share": [0.9, 0.1, 0.3]}
        ),
    }


def answers(*given: dict[str, object]) -> Reasoned[CompanyAnswer]:
    runs = [CompanyAnswer.model_validate(company(**one)) for one in given]
    return Reasoned[CompanyAnswer](name="23", runs=tuple(runs))


def test_answers_must_add_up() -> None:
    with pytest.raises(ValidationError, match="add up to 1"):
        CompanyAnswer.model_validate(company(layoffs=0.5))
    with pytest.raises(ValidationError, match="more than 1"):
        CompanyAnswer.model_validate(company(prices=0.9))


def test_facts_come_from_the_data_and_gaps_are_left_out(base: BaseYearData) -> None:
    facts = industry_facts(base, tables(base))
    building = facts.loc["23"]
    # The two detailed codes count, and the sector that holds them doesn't.
    assert building["share of sales by the four largest companies"] == pytest.approx(0.2)
    assert building["share of jobs in companies with under 20 people"] == pytest.approx(0.5)
    added = base.economy.va[0].sum()
    assert building["pay as a share of value added"] == pytest.approx(base.economy.va[0, 0] / added)
    sales = added / (1 - base.economy.A[:, 0].sum())
    assert building["profit for each dollar of sales"] == pytest.approx(
        base.economy.va[0, 1] / sales
    )
    customers = facts["how much staff deal with customers, from 0 to 1"]
    assert customers.between(0, 1).all()
    said = told(base, exposure(base), building, 0)
    assert said["industry"] == "construction"
    assert sum(said["where AI could save hours"].values()) == pytest.approx(1, abs=0.01)
    school = told(base, exposure(base), facts.loc["61"], base.industries.index("61"))
    assert "share of sales by the four largest companies" not in school
    assert np.isnan(concentration(tables(base)["concentration"], ["61"])).all()


def test_industries_are_asked_three_times(base: BaseYearData) -> None:
    ai = FakeAI(gives(company()))
    facts = {"industry": "construction", "quits": 0.05}
    found, _ = reason_company(ai, "23", facts)
    assert len(found.runs) == 3
    request = ai.sent[0][1][0].text  # type: ignore[union-attr]
    assert "- quits: 0.05" in request
    assert reason_company(FakeAI(gives(company(reasoning="In 2019 firms did."))), "23", facts)[
        0
    ].needs_review


def test_middle_shares_still_add_up() -> None:
    three = answers(
        {"layoffs": 0.6, "freezes": 0.2, "redeployment": 0.2},
        {"layoffs": 0.2, "freezes": 0.6, "redeployment": 0.2},
        {"layoffs": 0.2, "freezes": 0.2, "redeployment": 0.6},
    )
    table = company_table([three])
    assert table.shape == (1, len(CompanyChoice), 3)
    np.testing.assert_allclose(table[0, FREED, Level.CENTRAL], 1 / 3)
    generous = answers(
        {"prices": 0.8, "raises": 0.0, "investment": 0.2},
        {"prices": 0.0, "raises": 0.8, "investment": 0.2},
        {"prices": 0.6, "raises": 0.4, "investment": 0.0},
    )
    assert company_table([generous])[0, SAVED, Level.CENTRAL].sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="review industry 23"):
        company_table([Reasoned[CompanyAnswer](name="23", runs=())])


def test_odd_patterns_are_pointed_out_and_left_alone() -> None:
    table = np.zeros((4, len(CompanyChoice), 3))
    facts = pd.DataFrame(
        {
            "share of sales by the four largest companies": [0.1, 0.2, np.nan, 0.6],
            "share of workers who quit in a quarter": [0.1, 0.08, 0.05, 0.02],
            "unfilled openings for each job": [0.02, 0.03, 0.04, 0.05],
        }
    )
    table[:, CompanyChoice.PRICES, 1] = [0.8, 0.7, 0.0, 0.2]
    table[:, CompanyChoice.FREEZES, 1] = [0.6, 0.5, 0.4, 0.3]
    table[:, CompanyChoice.REDEPLOYMENT, 1] = [0.1, 0.2, 0.3, 0.4]
    assert odd_signs(table, facts) == []
    table[:, CompanyChoice.PRICES, 1] = [0.2, 0.3, 0.0, 0.9]
    table[:, CompanyChoice.REDEPLOYMENT, 1] = [0.4, 0.3, 0.2, 0.1]
    found = odd_signs(table, facts)
    assert len(found) == 2
    assert "pass on more" in found[0]


def test_how_much_of_costs_shows_up_in_prices() -> None:
    years = range(2015, 2023)
    costs = pd.Series(np.exp(np.cumsum([0, 0.02, 0.05, -0.01, 0.03, 0.04, 0.0, 0.06])), years)
    assert pass_through(costs**0.6 * 3, costs) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="too few years"):
        pass_through(costs[:3], costs)


def test_measured_prices_move_the_answer_by_a_fifth_at_most() -> None:
    table = company_table([answers({}, {}, {})] * 4)  # prices 0.5, raises 0.1, investment 0.2
    found = nudge_prices(table, np.array([0.6, 0.95, -0.4, np.nan]))
    np.testing.assert_allclose(found[:, CompanyChoice.PRICES, Level.CENTRAL], [0.6, 0.7, 0.3, 0.5])
    np.testing.assert_allclose(found[0, SAVED[1:], 1], [0.1, 0.2])
    full = nudge_prices(
        company_table([answers(*[{"prices": 0.7, "raises": 0.2, "investment": 0.1}] * 3)]),
        np.array([0.9]),
    )
    np.testing.assert_allclose(full[0, SAVED, 1], [0.9, 0.1 * 2 / 3, 0.1 / 3])
    np.testing.assert_allclose(full[0, FREED], table[0, FREED])
