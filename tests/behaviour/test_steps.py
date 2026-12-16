"""Facts from the invented country, then every command in order with a stand-in AI."""

import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from ripple_engine.conventions import Situation, TypeKey
from ripple_engine.run import run
from ripple_engine.store import pack, unpack
from ripple_engine.types import PolicyArrays

from behaviour import __main__ as steps
from behaviour.actions import ANSWERS
from behaviour.package import questions
from behaviour.reason import Notebook
from behaviour.situations import (
    can_happen,
    describe_homes,
    situation_facts,
    situation_words,
    weighted_percentile,
)
from behaviour.types import find_types, name_of
from pipeline.build import BaseYearData
from pipeline.download import saved_files
from pipeline.parse import save
from pipeline.release import assemble, save_base
from tests.behaviour.answers import company, household
from tests.behaviour.test_company import tables
from tests.behaviour.test_moments import interviews, person
from tests.fixtures.fake_ai import FakeAI, gives
from tests.fixtures.toy.snapshot import toy_params, toy_scenario
from tests.pipeline.test_release import VERSIONS, built, exposure, sources
from trials.models import System
from trials.prices import PostedPrice
from trials.runner.adapters.base import Ask, Reply, Turn

PARAMS = {
    "behaviour.example_pay_cut": 0.2,
    "behaviour.example_payment": 0.1,
    "prices.fall_noticed": 0.005,
}


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> BaseYearData:
    return built(tmp_path_factory.mktemp("laws"))


def test_budgets_add_up_for_every_household(base: BaseYearData) -> None:
    homes, data = describe_homes(base), base.households
    money = homes.money
    spending = data.hh_housing_cost + data.hh_committed_other + data.hh_flexible_budget
    spent = [
        money[name]
        for name in (
            "housing", "other fixed costs", "eating_out", "travel_and_entertainment",
            "big_purchases", "other_flexible", "groceries", "transport",
        )
    ]  # fmt: skip
    np.testing.assert_allclose(sum(spent) * 3, spending - data.hh_own_rent)
    working = data.p_status == 0
    cash = data.p_wage * base.labour.cash_share[data.p_industry] * working
    total = np.bincount(data.p_household, weights=cash, minlength=spending.size)
    earned = (money["main earner's pay"] + money["second earner's pay"]) * 3
    assert (earned <= total + 1e-6).all()
    assert earned.sum() > 0.9 * total.sum()
    assert (homes.benefit[money["main earner's pay"] > 0] > 0).all()
    assert (homes.nearby > 0).all()


def test_a_type_is_told_its_own_typical_numbers(base: BaseYearData) -> None:
    homes = describe_homes(base)
    poor, rich = (np.full(len(TypeKey), -1) for _ in range(2))
    poor[TypeKey.CUSHION], rich[TypeKey.CUSHION] = 0, 3
    job = Situation.MAIN_EARNER_LAID_OFF
    tight, easy = (situation_facts(key, job, homes) for key in (poor, rich))
    months = "months of fixed costs that savings cover"
    assert tight[months] < 1
    assert easy[months] > 6
    share = tight["unemployment benefit as a share of lost pay, by state"]
    assert 0 < share["low"] <= share["typical"] <= share["high"] < 1
    prices = situation_facts(poor, Situation.PRICES_FALL, homes)
    assert not any("benefit as" in name for name in prices)
    json.dumps(tight)  # what the language model reads
    assert all(
        value == float(f"{value:.3g}") for value in tight["typical dollars a month"].values()
    )


def test_savings_are_measured_against_what_is_really_paid(base: BaseYearData) -> None:
    """Rent that owners would pay themselves isn't a bill."""
    homes, data = describe_homes(base), base.households
    money = homes.money
    bills = money["housing"] + money["other fixed costs"] + money["payments on debts"]
    expected = np.minimum(data.hh_liquid_savings / bills, 1_000)
    np.testing.assert_allclose(money["months of fixed costs that savings cover"], expected)
    band = np.searchsorted((1, 3, 6), expected, side="right")
    assert (homes.keys[:, TypeKey.CUSHION] == band).all()
    assert (data.hh_own_rent > 0).any()


def test_typical_means_the_household_in_the_middle_by_weight(base: BaseYearData) -> None:
    homes = describe_homes(base)
    heavy = homes.weight.copy()
    heavy[7] = heavy.sum() * 2
    facts = situation_facts(
        np.full(len(TypeKey), -1), Situation.PRICES_FALL, replace(homes, weight=heavy)
    )
    assert facts["savings"] == pytest.approx(homes.money["savings"][7], rel=0.01)


def test_nobody_is_asked_about_a_second_earner_they_dont_have(base: BaseYearData) -> None:
    homes = describe_homes(base)
    alone = np.full(len(TypeKey), -1)
    alone[TypeKey.KIND] = 0
    assert not can_happen(alone, Situation.SECOND_EARNER_LAID_OFF, homes)
    assert can_happen(alone, Situation.MAIN_EARNER_LAID_OFF, homes)
    assert can_happen(np.full(len(TypeKey), -1), Situation.SECOND_EARNER_LAID_OFF, homes)
    assert situation_facts(alone, Situation.PRICES_FALL, homes)["second adult"] == "none"


def test_situations_in_plain_words() -> None:
    for situation in ANSWERS:
        assert situation_words(situation, PARAMS)
    assert "20% less pay" in situation_words(Situation.HOURS_OR_PAY_CUT, PARAMS)
    assert "0.5% less" in situation_words(Situation.PRICES_FALL, PARAMS)


def test_percentiles_by_weight() -> None:
    values, weight = np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 8.0])
    assert [weighted_percentile(values, weight, one) for one in (0.1, 0.5, 0.95)] == [1, 2, 3]


# --- the commands ---

ALPHA = System(id="alpha", provider="A", version="alpha-1", adapter="anthropic", open_weights=False)


@pytest.fixture
def world(tmp_path: Path, base: BaseYearData, monkeypatch: pytest.MonkeyPatch) -> Path:
    save_base(base, tmp_path / "base")
    save(tables(base), tmp_path / "tidy")
    (tmp_path / "exposure.npz").write_bytes(pack(exposure(base)))
    for name in ("config", "params"):
        (tmp_path / name).mkdir()
    (tmp_path / "config" / "llm.yaml").write_text(yaml.safe_dump({"reason": "alpha"}))
    (tmp_path / "params" / "registry.yaml").write_bytes(
        (steps.ROOT / "params" / "registry.yaml").read_bytes()
    )
    jobs = [
        person(home, month, work, HRYEAR4=year)
        for year in (2022, 2023)
        for home in range(60)
        for month, work in ((1, 4), (4, 1 if home < 30 else 4))
    ]
    for source, name, rows in (
        ("census_cps_basic", "apr23pub.csv", jobs),
        ("bls_ce_pumd", "fmli231.csv", interviews()),
    ):
        folder = saved_files(source, tmp_path / "raw")
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(folder / name, index=False)
    price = PostedPrice.model_validate(
        {"provider": "A", "version": "alpha-1", "input": 2, "cached_input": 1, "cache_write": 2,
         "output": 10, "read_on": "2026-01-01", "page": "https://a.example"}
    )  # fmt: skip
    for name, value in {
        "ROOT": tmp_path, "RAW": tmp_path / "raw", "TIDY": tmp_path / "tidy",
        "BASE": tmp_path / "base", "EXPOSURE": tmp_path / "exposure.npz",
        "ANSWERED": tmp_path / "answers", "RESULTS": tmp_path / "results",
        "read_systems": lambda: (ALPHA,), "read_prices": lambda: (price,),
    }.items():  # fmt: skip
        monkeypatch.setattr(steps, name, value)
    return tmp_path


def situation_of(request: str) -> Situation:
    return next(one for one in ANSWERS if situation_words(one, PARAMS) in request)


def sensible(turns: Sequence[Turn], corrected: float = 0.1) -> Reply:
    """Cuts by savings, except that one kind of home gets it wrong until it is asked again."""
    asked = turns[0]
    assert isinstance(asked, Ask)
    if "The industry." in asked.text:
        return gives(company())
    found = re.search(r'fixed costs that savings cover": ([\d.]+)', asked.text)
    assert found
    months = float(found.group(1))
    cut = float(np.interp(months, [0, 1, 3, 6], [0.4, 0.35, 0.3, 0.2]))
    if "An earlier answer" in asked.text:
        cut = corrected
    elif months > 6:
        cut = 0.5
    situation = situation_of(asked.text)
    return gives(household(situation, cut=cut))


def test_from_questions_to_the_numbers_the_model_reads(
    world: Path, base: BaseYearData, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    ai = FakeAI(sensible)
    monkeypatch.setattr(steps, "connect", lambda _: ai)
    homes = describe_homes(base)
    types = find_types(homes.keys)
    asked = questions(types, homes)
    total = len(asked) + len(base.industries)
    assert steps.main(["plan"]) == 0
    assert f"0 of {total} questions answered" in capsys.readouterr().out

    # Work stops at the spending limit, and the next run carries on where it stopped.
    assert steps.main(["households", "--max-dollars", "0.001"]) == 1
    assert len(ai.sent) == 3 * steps.AT_ONCE
    assert steps.main(["households", "--max-dollars", "100"]) == 0
    assert len(ai.sent) == 3 * len(asked)
    assert steps.main(["companies", "--max-dollars", "100"]) == 0
    assert len(ai.sent) == 3 * total
    steps.main(["companies", "--max-dollars", "100"])
    assert "spent $0.00" in capsys.readouterr().out

    # Homes with the most savings said they would cut more than others: they are asked once more.
    assert steps.main(["again", "--max-dollars", "100"]) == 0
    more = len(ai.sent) - 3 * total
    assert more > 0
    book = Notebook(world / "answers")
    retried = [one for one in asked if book.read(one.name, ANSWERS[one.situation]).asked_again]
    assert len(retried) == more / 3
    assert {types.keys[one.row, TypeKey.CUSHION] for one in retried} == {3}
    steps.main(["again", "--max-dollars", "100"])
    assert len(ai.sent) == 3 * total + more

    steps.main(["results"])
    report = json.loads((world / "results" / "report.json").read_text())
    assert report["types"] == len(types.keys)
    assert report["put_in_order"] == []
    assert report["largest_shift"] <= 1
    assert len(report["not_measured"]) == 3
    assert not report["held_out_year"]["passed"]  # 900 homes are too few to compare
    texts = json.loads((world / "results" / "reasoning.json").read_text())
    assert len(texts["households"]) == len(asked)
    assert set(texts["companies"]) == set(base.industries)

    # The engine runs on what comes out.
    found = unpack(PolicyArrays, (world / "results" / "policies.npz").read_bytes())
    snapshot = assemble(base, exposure(base), found, VERSIONS, sources())
    scenario = toy_scenario(horizon_quarters=4)
    result = run(snapshot, scenario, toy_params(scenario), 1)
    assert result.scenario


def test_answers_that_fail_wait_for_a_person(
    world: Path, base: BaseYearData, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    industry = base.industries[0]
    monkeypatch.setattr(
        steps, "connect", lambda _: FakeAI(gives(company(reasoning="Surveys show this.")))
    )
    steps.main(["companies", "--max-dollars", "100"])
    assert f"review   {industry}" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no answer yet"):
        steps.main(["approve", "--question", industry, "--name", "Ana"])
    path = world / "answers" / f"{industry}.json"
    content = json.loads(path.read_text()) | {"runs": [company()]}
    path.write_text(json.dumps(content))
    steps.main(["approve", "--question", industry, "--name", "Ana"])
    assert json.loads(path.read_text())["reviewed_by"] == "Ana"
    name = f"{name_of(np.zeros(8, dtype=int))}.prices_fall"
    one = {"name": name, "runs": [household(Situation.PRICES_FALL)], "problems": ["late"]}
    (world / "answers" / f"{name}.json").write_text(json.dumps(one))
    steps.main(["approve", "--question", name, "--name", "Ana"])
    kept = Notebook(world / "answers").read(name, ANSWERS[Situation.PRICES_FALL])
    assert not kept.needs_review
