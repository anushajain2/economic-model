import base64
import json
import zlib
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from ripple_engine import scenario as s
from ripple_engine.conventions import ENGINE_VERSION

from tests.fixtures.toy.snapshot import scenario_dict, toy_scenario, toy_snapshot

NO_POLICY = s.Policy()
ALL_TO_ADULTS = {"equal_payment_per_adult": 1.0, "deficit_reduction": 0.0}
CUSTOM = {
    "layoffs": 0.3,
    "freezes": 0.3,
    "redeployment": 0.4,
    "prices": 0.5,
    "raises": 0.1,
    "investment": 0.1,
}


def ai(**changes: Any) -> dict[str, Any]:
    settings: dict[str, Any] = scenario_dict()["ai"]
    return settings | changes


# --- validation ---


@pytest.mark.parametrize(
    "changes",
    [
        {"ai": ai(spread=1.1)},
        {"ai": ai(spread="1.0")},
        {"ai": ai(years_to_peak=0.5)},
        {"ai": ai(years_to_peak=11)},
        {"ai": ai(ai_cost_scale=0.4)},
        {"ai": ai(ai_cost_scale=2.1)},
        {"ai": ai(evidence="published")},
        {"ai": ai(overrides=[{"spread": 1.0, "years_to_peak": 2}])},  # names nothing
        {
            "ai": ai(
                overrides=[{"occupation": "a", "industry": "b", "spread": 1.0, "years_to_peak": 2}]
            )
        },
        {"ai": ai(overrides=[{"occupation": "a", "spread": 1.0, "years_to_peak": 2}] * 2)},
        {"companies": {"behaviour": "generous"}},
        {"companies": {"behaviour": "custom"}},  # without its shares
        {"companies": {"behaviour": "lean", "custom": CUSTOM}},
        {"companies": {"behaviour": "custom", "custom": CUSTOM | {"layoffs": 0.4}}},
        {"companies": {"behaviour": "custom", "custom": CUSTOM | {"prices": 0.9}}},
        {"new_work_per_job_automated": 1.5},
        {"policy": {"revenue_use": {"equal_payment_per_adult": 0.9, "deficit_reduction": 0.0}}},
        {"policy": {"unemployment_benefits": {"formula_scale": 0.4}}},
        {"policy": {"unemployment_benefits": {"max_weeks_scale": 2.5}}},
        {"policy": {"ai_usage_tax": -0.1}},
        {"policy": {"corporate_tax": {"mode": "points", "change": -0.01}}},
        {"start": "2027"},
        {"horizon_quarters": 0},
        {"horizon_quarters": 21},
        {"uncertainty": {"runs": 0, "seed": 1}},
        {"surprise": 1},
    ],
)
def test_rejects(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        toy_scenario(**changes)


def test_custom_company_behaviour() -> None:
    chosen = toy_scenario(companies={"behaviour": "custom", "custom": CUSTOM}).companies
    assert chosen.custom is not None
    assert chosen.custom.layoffs == 0.3


def test_policy_is_off_by_default() -> None:
    assert NO_POLICY.corporate_tax.change == 0.0
    assert NO_POLICY.ai_usage_tax == 0.0
    assert NO_POLICY.revenue_use.deficit_reduction == 1.0
    assert NO_POLICY.unemployment_benefits.formula_scale == 1.0


@pytest.mark.parametrize(
    ("mode", "change", "rate"),
    [("relative", 0.20, 0.252), ("points", 0.20, 0.41), ("points", 0.0, 0.21)],
)
def test_corporate_tax_rate(mode: str, change: float, rate: float) -> None:
    tax = s.CorporateTax.model_validate({"mode": mode, "change": change})
    assert s.corporate_tax_rate(tax, 0.21) == pytest.approx(rate, abs=1e-12)


def test_corporate_tax_rate_above_the_limit_is_rejected() -> None:
    tax = s.CorporateTax(mode="points", change=0.25)
    with pytest.raises(s.ScenarioError, match=r"0\.46"):
        s.corporate_tax_rate(tax, 0.21)


# --- against the data ---


def test_versions_must_match_and_are_both_named() -> None:
    meta = toy_snapshot().meta
    s.check_scenario(toy_scenario(), meta)
    version = scenario_dict()["version"]
    with pytest.raises(s.ScenarioError, match=r"data.*2023\.4.*2024\.1"):
        s.check_scenario(toy_scenario(version=version | {"data": "2023.4"}), meta)
    with pytest.raises(s.ScenarioError, match=rf"engine.*9\.9\.9.*{ENGINE_VERSION}"):
        s.check_scenario(toy_scenario(version=version | {"engine": "9.9.9"}), meta)


def test_overrides_must_name_existing_codes() -> None:
    meta = toy_snapshot().meta
    known = [
        {"occupation": "Clerks", "spread": 1.0, "years_to_peak": 2},
        {"industry": "Farm", "spread": 0.5, "years_to_peak": 3},
    ]
    s.check_scenario(toy_scenario(ai=ai(overrides=known)), meta)
    for unknown in ({"occupation": "Farm"}, {"industry": "Clerks"}):
        override = unknown | {"spread": 1.0, "years_to_peak": 2}
        with pytest.raises(s.ScenarioError, match=next(iter(unknown.values()))):
            s.check_scenario(toy_scenario(ai=ai(overrides=[override])), meta)


# --- baseline ---


def test_baseline_has_no_ai_and_no_policy() -> None:
    scenario = toy_scenario(
        ai=ai(overrides=[{"occupation": "Clerks", "spread": 1.0, "years_to_peak": 2}]),
        companies={"behaviour": "lean"},
        policy={
            "corporate_tax": {"mode": "relative", "change": 0.2},
            "ai_usage_tax": 0.1,
            "revenue_use": ALL_TO_ADULTS,
            "unemployment_benefits": {"formula_scale": 2.0},
        },
    )
    baseline = s.baseline_of(scenario)
    assert baseline.ai.spread == 0.0
    assert baseline.ai.overrides == ()
    assert baseline.policy == NO_POLICY
    assert baseline.companies == scenario.companies
    assert baseline.uncertainty == scenario.uncertainty


# --- hash and links ---


def test_hash_ignores_key_order_and_number_style() -> None:
    first = scenario_dict()
    second = dict(reversed(first.items())) | {"new_work_per_job_automated": 0}
    assert s.scenario_hash(toy_scenario()) == s.scenario_hash(s.Scenario.model_validate(second))
    assert len(s.scenario_hash(toy_scenario())) == 64


def test_hash_changes_with_the_scenario() -> None:
    assert s.scenario_hash(toy_scenario()) != s.scenario_hash(toy_scenario(ai=ai(spread=0.5)))
    assert s.scenario_hash(toy_scenario(ai=ai(spread=0.0))) == s.scenario_hash(
        toy_scenario(ai=ai(spread=-0.0))
    )


share = st.floats(0.0, 1.0)


@st.composite
def scenarios(draw: st.DrawFn) -> s.Scenario:
    first = draw(share)
    return toy_scenario(
        label=draw(st.text(min_size=1, max_size=30).filter(str.strip)),
        ai=ai(
            spread=draw(share),
            years_to_peak=draw(st.floats(1.0, 10.0)),
            ai_cost_scale=draw(st.floats(0.5, 2.0)),
        ),
        new_work_per_job_automated=draw(share),
        policy={
            "ai_usage_tax": draw(share),
            "revenue_use": {"retraining": first, "deficit_reduction": 1.0 - first},
        },
        uncertainty={"runs": 64, "seed": draw(st.integers(0, 2**63))},
    )


@settings(max_examples=1000, deadline=None)
@given(scenarios())
def test_links_reproduce_the_scenario(scenario: s.Scenario) -> None:
    token = s.to_url_token(scenario)
    assert set(token) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
    assert s.from_url_token(token) == scenario


def deflate(data: bytes) -> str:
    packer = zlib.compressobj(wbits=-15)
    return base64.urlsafe_b64encode(packer.compress(data) + packer.flush()).decode().rstrip("=")


@pytest.mark.parametrize(
    "token",
    [
        "",
        "not a token!",
        "AAAA",
        deflate(b"not json"),
        deflate(json.dumps({"scenario": "x"}).encode()),
        deflate(b" " * 50_000_000),  # tiny link, huge contents
        deflate(toy_scenario().model_dump_json().encode() + b" " * 50_000_000),
    ],
)
def test_bad_links_are_rejected(token: str) -> None:
    with pytest.raises(s.ScenarioError, match="link"):
        s.from_url_token(token)
