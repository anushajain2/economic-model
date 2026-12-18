import dataclasses
import io
import json
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from ripple_engine import io_model
from ripple_engine import trace as t
from ripple_engine.conventions import CompanyChoice, Unit, ValueAdded
from ripple_engine.measures import MEASURES, SUMMARIES
from ripple_engine.nodes import COMPUTED, engine_graph
from ripple_engine.run import run
from ripple_engine.scenario import baseline_of
from ripple_engine.slices import HouseholdGroup, RunContext, explain_slice
from ripple_engine.types import RunResult, Series, Snapshot, SparseMatrix, array_specs

from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.snapshot import (
    TOY_REGISTRY,
    scenario_dict,
    toy_params,
    toy_scenario,
    toy_snapshot,
)

SNAPSHOT = toy_snapshot()
META = SNAPSHOT.meta
PARAMS = toy_params()
GRAPH = engine_graph(TOY_REGISTRY)
LEAF_KINDS = {"data", "trial", "reasoning", "assumption"}


def computed(pattern: str, *inputs: str, start: tuple[str, ...] = ()) -> t.NodeTemplate:
    return t.NodeTemplate(pattern, "A label", Unit.COUNT, "a formula", inputs=inputs, start=start)


LEAF = t.leaf("data.x.y", "Some data", Unit.COUNT, "data", "x.y")


SETTINGS = {
    "ai.spread": 1.0,
    "ai.ai_cost_scale": 1.5,
    "policy.ai_usage_tax": 0.1,
    "policy.corporate_tax": 0.05,
}
TO_ADULTS, TO_FIRMS = 0.5, 0.3  # of policy revenue


def eventful_run(quarters: int = 5, snapshot: Snapshot = SNAPSHOT) -> RunResult:
    """A run in which AI spreads fast and every kind of tax and payment is in use."""
    ai = scenario_dict()["ai"] | {"ai_cost_scale": SETTINGS["ai.ai_cost_scale"]}
    policy = {
        "ai_usage_tax": SETTINGS["policy.ai_usage_tax"],
        "corporate_tax": {"mode": "points", "change": SETTINGS["policy.corporate_tax"]},
        "revenue_use": {
            "equal_payment_per_adult": TO_ADULTS,
            "wage_subsidy": TO_FIRMS,
            "deficit_reduction": 1 - TO_ADULTS - TO_FIRMS,
        },
    }
    return run(snapshot, toy_scenario(horizon_quarters=quarters, ai=ai, policy=policy), PARAMS, 1)


# --- describing calculations ---


def test_traced_functions_are_unchanged() -> None:
    def double(x: float) -> float:
        return x + x

    described = t.traced("a.b", label="Double", unit=Unit.COUNT, formula_words="x + x")(double)
    assert described is double
    assert t.template_of(described).id_pattern == "a.b"


def test_undescribed_functions_are_an_error() -> None:
    with pytest.raises(t.TraceError, match="nominal_sales"):
        t.template_of(io_model.nominal_sales)


@pytest.mark.parametrize("pattern", ["Prices.x", "single", "a.{industry}.b", "a.{x}.{y}", "a.{bad"])
def test_bad_patterns_are_rejected(pattern: str) -> None:
    with pytest.raises(t.TraceError, match="pattern"):
        computed(pattern, "data.x.y")


# --- the graph ---


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        ([computed("a.b", "c.d")], "c.d"),  # unknown input
        ([computed("a.b", "a.c"), computed("a.c", "a.b")], "circle"),
        ([computed("a.b", "a.b")], "circle"),
        ([computed("a.b", "a.b@previous")], "start"),  # nothing before the first quarter
        ([computed("a.b")], "inputs"),
        ([computed("a.b", "data.x.y"), computed("a.b", "data.x.y")], "twice"),
        ([computed("a.b", "a.c.{industry}"), computed("a.c.{industry}", "data.x.y")], "industry"),
        ([computed("a.b", "a.c"), computed("a.c.{industry}", "data.x.y")], "a.c"),
        ([computed("a.b", "data.x.y@previous")], "start"),
    ],
)
def test_broken_graphs_are_rejected(nodes: list[t.NodeTemplate], message: str) -> None:
    with pytest.raises(t.TraceError, match=message):
        t.build_graph([*nodes, LEAF])


def test_feedback_through_last_quarter_is_allowed() -> None:
    nodes = [
        computed("a.b", "a.c@previous", "data.x.y"),
        computed("a.c", "a.b", start=("data.x.y",)),
    ]
    graph = t.build_graph([*nodes, LEAF])
    assert t.inputs_at(graph, "a.b", 2) == [("a.c", 1), ("data.x.y", 2)]
    assert t.inputs_at(graph, "a.b", 0) == [("data.x.y", 0)]


def test_same_and_every_industry_are_kept_apart() -> None:
    output = t.resolve(GRAPH, "output.industry.farm")
    assert "demand.home.industry.*" in output.inputs
    price = t.resolve(GRAPH, "prices.industry.farm")
    assert "prices.target_change.industry.farm" in price.inputs
    assert price.previous == ("prices.industry.farm",)


def test_unknown_ids_are_an_error() -> None:
    for node_id in ("prices.missing", "prices.industry", "employment.total.farm"):
        with pytest.raises(t.TraceError, match=node_id):
            t.resolve(GRAPH, node_id)


def all_node_ids(result: RunResult) -> list[str]:
    return t.RunValues(result, META, GRAPH).node_ids()


def test_every_number_in_a_run_traces_back_to_its_sources() -> None:
    result = run(SNAPSHOT, toy_scenario(horizon_quarters=2), PARAMS, seed=1)
    ids = all_node_ids(result)
    assert "prices.industry.farm" in ids
    assert "prices.category.eating_out" in ids
    assert len(ids) == sum(1 if v.ndim == 1 else v.shape[1] for v in result.baseline.values())
    for node_id in ids:
        nodes = t.chain(GRAPH, node_id)
        assert nodes[0].id == node_id
        seen = {node.id for node in nodes}
        for node in nodes:
            following = {*node.inputs, *node.previous, *node.start}
            assert following <= seen
            assert bool(following) != (node.template.kind in LEAF_KINDS)
            assert (node.template.leaf is not None) == (node.template.kind in LEAF_KINDS)


def test_stepping_back_always_reaches_the_base_year() -> None:
    plain = (template.id_pattern.replace("{", "").replace("}", "") for template in COMPUTED)
    pending = {(node_id, 19) for node_id in plain}
    for _ in range(400):
        pending = {step for item in pending for step in t.inputs_at(GRAPH, *item)}
        assert all(quarter >= 0 for _, quarter in pending)
        if not pending:
            return
    pytest.fail(f"never ends: {sorted(pending)[:5]}")


def test_placeholders_are_shown_as_assumptions() -> None:
    speed = t.resolve(GRAPH, "parameter.prices.adjustment_speed").template
    assert speed.kind == "assumption"  # a placeholder isn't evidence
    assert t.resolve(GRAPH, "parameter.tax.corporate_rate").template.kind == "data"


def test_reasoned_parameters_point_to_the_reasoning() -> None:
    entry = TOY_REGISTRY.get("imports.price_response").model_copy(update={"placeholder": False})
    node = t.parameter_leaf(entry)
    assert node.leaf == t.LeafRef("reasoning", "docs/reasoning/toy.md", None)


def test_graph_file_is_the_same_every_time() -> None:
    text = GRAPH.to_json()
    assert text == engine_graph(TOY_REGISTRY).to_json()
    nodes = {node["id"]: node for node in json.loads(text)["nodes"]}
    assert nodes["balances.firms"]["start"] == ["assumption.opening_balances"]
    assert nodes["data.labour.emp"]["leaf"]["ref"] == "labour.emp"


# --- recording ---


def test_recording_returns_a_new_recorder() -> None:
    empty = t.Recorder()
    full = t.record(empty, computed("a.b", "data.x.y"), 3.0, 0)
    assert len(empty.values) == 0
    assert t.collect(full)["a.b"].tolist() == [3.0]


def test_recorded_values_cannot_change_afterwards() -> None:
    value = np.array([1.0, 2.0])
    recorder = t.record(t.Recorder(), computed("a.b.{industry}", "data.x.y"), value, 0)
    value[0] = 99.0
    assert t.collect(recorder)["a.b"].tolist() == [[1.0, 2.0]]


def test_recording_mistakes_are_caught() -> None:
    one, many = computed("a.b", "data.x.y"), computed("a.c.{industry}", "data.x.y")
    recorder = t.record(t.Recorder(), one, 1.0, 0)
    with pytest.raises(t.TraceError, match="twice"):
        t.record(recorder, one, 1.0, 0)
    with pytest.raises(t.TraceError, match="shape"):
        t.record(recorder, many, 1.0, 0)
    with pytest.raises(t.TraceError, match="shape"):
        t.record(recorder, one, np.ones(2), 1)
    with pytest.raises(t.TraceError, match="finite"):
        t.record(recorder, one, float("nan"), 1)
    with pytest.raises(t.TraceError, match=r"a\.c"):
        t.close_quarter(recorder, [one, many], 0)


def test_runs_hold_exactly_the_described_numbers() -> None:
    first = run(SNAPSHOT, toy_scenario(horizon_quarters=1), PARAMS, seed=1)
    second = run(SNAPSHOT, toy_scenario(horizon_quarters=1), PARAMS, seed=2)
    assert list(first.baseline) == list(second.baseline)
    assert set(first.baseline) == {template.family for template in COMPUTED}


# --- do the formulas on screen give the numbers on screen? ---


class Used:
    """Hands out a run's values and notes which ones were asked for."""

    def __init__(self, values: Series, snapshot: Snapshot) -> None:
        self.values, self.snapshot = values, snapshot
        self.names: set[str] = set()

    def now(self, family: str) -> Any:
        self.names.add(family)
        return self.values[family][1:]

    def before(self, family: str) -> Any:
        self.names.add(f"{family}@previous")
        return self.values[family][:-1]

    def data(self, name: str) -> Any:
        self.names.add(f"data.{name.lower()}")
        group, array = name.split(".")
        return getattr(getattr(self.snapshot, group), array)

    def parameter(self, name: str) -> float:
        self.names.add(f"parameter.{name}")
        return PARAMS[name]

    def foreign_prices(self) -> Any:
        self.names.add("assumption.foreign_prices")
        return np.ones(3)

    def note(self, *names: str) -> None:
        """Inputs that make no difference with this run's settings."""
        self.names.update(names)

    def setting(self, name: str) -> float:
        self.names.add(f"scenario.{name}")
        return SETTINGS[name]

    def ai_suppliers(self) -> Any:
        self.names.add("assumption.ai_suppliers")
        return np.array([0.0, 0.0, 1.0])

    def company_share(self, choice: CompanyChoice) -> Any:
        self.note("scenario.companies")
        return self.data("policies.company")[:, choice, 1]


def at_market_prices(u: Used, bought: Any) -> Any:
    """Total cost of real purchases, split between home and foreign sellers."""
    share = u.now("imports.share.industry")
    price = (1 - share) * u.now("prices.industry") + share * u.foreign_prices()
    return (price * bought).sum(axis=1)


def investment(u: Used) -> Any:
    """Real investment by the industry it is bought from."""
    bought = u.data("economy.final_demand")[:, 1]
    surplus = u.data("economy.va")[:, ValueAdded.OPERATING_SURPLUS]
    share, rate = u.data("economy.corporate_share"), u.parameter("tax.corporate_rate")
    state = u.data("economy.state_corporate_tax")
    less_profit = share * u.setting("policy.corporate_tax") / (1 - share * rate - state)
    response = u.data("policies.company")[:, CompanyChoice.TAX_RESPONSE, 1]
    kept = 1 - (surplus * response * less_profit).sum() / surplus.sum()
    extra = u.now("investment.ai.industry").sum(axis=1)
    return kept * bought + extra[:, None] * bought / bought.sum()


def home_demand(u: Used) -> Any:
    final = u.data("economy.final_demand")
    at_home = u.now("demand.consumption.industry") + final[:, 2] + investment(u)
    return (1 - u.now("imports.share.industry")) * at_home + final[:, 3]


def category_prices(u: Used) -> Any:
    share = u.now("imports.share.industry")
    price = (1 - share) * u.now("prices.industry") + share * u.foreign_prices()
    return price @ u.data("bridge.pce_to_industry").T


def ai_prices(u: Used) -> Any:
    share = u.now("imports.share.industry")
    return ((1 - share) * u.now("prices.industry") + share * u.foreign_prices()) @ u.ai_suppliers()


def output(u: Used) -> Any:
    """Solves the AI purchases and the output they depend on together, quarter by quarter."""
    home = u.data("economy.A_dom")
    spent = u.now("ai_spending.per_output.industry") / u.now("prices.ai")[:, None]
    from_home = u.ai_suppliers() * (1 - u.now("imports.share.industry"))
    demand = u.now("demand.home.industry")
    return [
        np.linalg.solve(np.eye(3) - home - np.outer(from_home[q], spent[q]), demand[q])
        for q in range(len(demand))
    ]


def saved_per_dollar(u: Used, rise: Any) -> Any:
    """Hours AI does per dollar of output, by quarter, industry and occupation."""
    u.note("scenario.ai.overrides", "scenario.ai.evidence", "data.exposure.activity_status")
    workers = u.data("labour.emp") / u.now("output.base_year.industry")[0][:, None]
    cost = u.data("exposure.ai_cost_share") * u.setting("ai.ai_cost_scale")
    worth_it = cost * (1 + u.setting("policy.ai_usage_tax")) < 1
    saved = u.now("exposure.occupation")[0] * worth_it
    return rise[:, :, None] * workers * u.data("labour.hours") * saved


def hours_per_output(u: Used) -> Any:
    rise = u.now("adoption.industry") - u.data("exposure.adoption_today")
    return saved_per_dollar(u, rise)


def newly_freed_jobs(u: Used, choice: CompanyChoice) -> Any:
    """Whole jobs' worth of the hours freed since last quarter that go to one choice."""
    u.note("data.households.p_status", "data.households.hh_weight")
    rise = u.now("adoption.industry") - u.before("adoption.industry")
    hours = saved_per_dollar(u, rise) * u.before("output.industry")[:, :, None]
    jobs = hours.sum(axis=2) / u.data("labour.hours")[0]
    return jobs * u.company_share(choice)


def within_quits(u: Used, choice: CompanyChoice) -> Any:
    """Freezes fit within normal departures here, so layoffs take nothing over from them."""
    jobs = newly_freed_jobs(u, choice)
    leaving = u.before("employment.industry") * u.data("labour.quit_rate") * 0.1
    assert (newly_freed_jobs(u, CompanyChoice.FREEZES) < leaving).all()
    return jobs


def savings(u: Used) -> Any:
    hourly = u.data("labour.wage") / u.data("labour.hours")
    cost = u.data("exposure.ai_cost_share") * u.setting("ai.ai_cost_scale")
    left = 1 - cost * (1 + u.setting("policy.ai_usage_tax"))
    per_dollar = (hours_per_output(u) * hourly * left).sum(axis=2)
    return per_dollar * u.before("output.industry")


def adoption(u: Used) -> Any:
    u.note("scenario.ai.overrides", "data.labour.emp", "scenario.ai.years_to_peak")
    today = u.data("exposure.adoption_today")
    k = u.parameter("adoption.steepness") / 20
    quarter = np.arange(2.0, 2 + len(u.values["wages.total"][1:]))[:, None]
    curve = 1 / (1 + np.exp(-k * (quarter - 10)))
    low, high = 1 / (1 + np.exp(k * 10)), 1 / (1 + np.exp(-k * 10))
    room = u.setting("ai.spread") * u.data("exposure.kappa") - today
    return today + room * (curve - low) / (high - low)


def exposure(u: Used) -> Any:
    u.note("data.exposure.limit_discount")
    tasks = u.data("exposure.task_weight")
    saved = u.data("exposure.activity_saving")[u.data("exposure.task_activity")[tasks.rows], 1]
    by_job = np.bincount(tasks.cols, weights=tasks.values * saved)
    return np.tile(by_job, (QUARTERS, 1))


def base_output(u: Used) -> Any:
    final = u.data("economy.final_demand")
    demand = (1 - u.data("economy.import_share")) * final[:, :3].sum(axis=1) + final[:, 3]
    return np.tile(np.linalg.solve(np.eye(3) - u.data("economy.A_dom"), demand), (QUARTERS, 1))


def ai_per_output(u: Used) -> Any:
    hourly = u.data("labour.wage") / u.data("labour.hours")
    cost = hourly * u.data("exposure.ai_cost_share") * u.setting("ai.ai_cost_scale")
    return (hours_per_output(u) * cost).sum(axis=2)


def corporate_tax(u: Used) -> Any:
    rate = u.parameter("tax.corporate_rate") + u.setting("policy.corporate_tax")
    profit = np.maximum(u.before("profits.industry"), 0)
    share, state = u.data("economy.corporate_share"), u.data("economy.state_corporate_tax")
    return (rate * share + state) * profit


def dividends(u: Used) -> Any:
    left = u.before("profits.industry") - corporate_tax(u)
    return np.maximum(left, 0) @ u.data("economy.payout")


def policy_revenue(u: Used) -> Any:
    """Last quarter's AI tax, and the extra corporate tax that a higher rate brings in."""
    u.note("parameter.tax.corporate_rate", "scenario.policy.revenue_use")
    taxed = np.maximum(u.before("profits.industry"), 0) @ u.data("economy.corporate_share")
    return taxed * u.setting("policy.corporate_tax") + u.before("taxes.ai.total")


def production_tax(u: Used) -> Any:
    collected = u.data("economy.va")[:, ValueAdded.PRODUCTION_TAXES]
    rate = collected / u.now("output.base_year.industry")[0]
    return rate * u.now("output.industry") * u.now("prices.industry")


def profits(u: Used) -> Any:
    home, every = u.data("economy.A_dom"), u.data("economy.A")
    price, output = u.now("prices.industry"), u.now("output.industry")
    unit_inputs = price @ home + u.foreign_prices() @ (every - home)
    ai = u.now("ai_spending.industry") * (1 + u.setting("policy.ai_usage_tax"))
    wages = u.now("wages.industry")
    subsidy = u.now("wage_subsidy.total")[:, None] * wages / wages.sum(axis=1, keepdims=True)
    return output * (price - unit_inputs) - wages - ai - production_tax(u) + subsidy


def imports(u: Used) -> Any:
    final = u.data("economy.final_demand")
    foreign_inputs = u.data("economy.A") - u.data("economy.A_dom")
    inputs = u.now("output.industry") @ (u.foreign_prices() @ foreign_inputs)
    bought = u.now("demand.consumption.industry") + final[:, 2] + investment(u)
    share = u.now("imports.share.industry")
    ai_bought = u.now("ai_spending.industry").sum(axis=1) / u.now("prices.ai")
    ai_abroad = ai_bought * (share * u.foreign_prices() @ u.ai_suppliers())
    return inputs + ai_abroad + (share * u.foreign_prices() * bought).sum(axis=1)


QUARTERS = 4  # compared below, after the first

FORMULAS: dict[str, Callable[[Used], Any]] = {
    "prices.target_change.industry": lambda u: (
        -u.now("price_cut_share.industry") @ np.linalg.inv(np.eye(3) - u.data("economy.A_dom"))
    ),
    "prices.industry": lambda u: (
        u.before("prices.industry")
        + u.parameter("prices.adjustment_speed")
        * (1 + u.now("prices.target_change.industry") - u.before("prices.industry"))
    ),
    "imports.share.industry": lambda u: (
        u.data("economy.import_share")
        * (u.now("prices.industry") / u.foreign_prices()) ** u.parameter("imports.price_response")
    ),
    "prices.category": category_prices,
    "demand.consumption.industry": lambda u: (
        (u.now("spending.category") / u.now("prices.category")) @ u.data("bridge.pce_to_industry")
    ),
    "demand.home.industry": home_demand,
    "exposure.occupation": exposure,
    "adoption.industry": adoption,
    "output.base_year.industry": base_output,
    "output.industry": output,
    "freed_hours.industry": lambda u: hours_per_output(u).sum(axis=2) * u.now("output.industry"),
    "freed_hours.occupation": lambda u: (
        hours_per_output(u) * u.now("output.industry")[:, :, None]
    ).sum(axis=1),
    "ai_spending.per_output.industry": ai_per_output,
    "ai_spending.industry": lambda u: (
        u.now("ai_spending.per_output.industry") * u.now("output.industry")
    ),
    "taxes.ai.total": lambda u: (
        u.now("ai_spending.industry").sum(axis=1) * u.setting("policy.ai_usage_tax")
    ),
    "prices.ai": ai_prices,
    "unemployment.rate": lambda u: (
        u.now("unemployment.total") / (u.now("unemployment.total") + u.now("employment.total"))
    ),
    "wages.total": lambda u: u.now("wages.industry").sum(axis=1),
    "profits.industry": profits,
    "layoffs.ai.industry": lambda u: within_quits(u, CompanyChoice.LAYOFFS),
    "freeze.industry": lambda u: within_quits(u, CompanyChoice.FREEZES),
    "redeploy.industry": lambda u: newly_freed_jobs(u, CompanyChoice.REDEPLOYMENT),
    "savings.industry": savings,
    "price_cut_share.industry": lambda u: (
        u.now("savings.industry")
        * u.company_share(CompanyChoice.PRICES)
        / u.before("output.industry")
    ),
    "raises.industry": lambda u: u.now("savings.industry") * u.company_share(CompanyChoice.RAISES),
    "investment.ai.industry": lambda u: (
        u.now("savings.industry") * u.company_share(CompanyChoice.INVESTMENT)
    ),
    "savings.prices.industry": lambda u: (
        u.now("price_cut_share.industry") * u.before("output.industry")
    ),
    "savings.kept.industry": lambda u: (
        u.now("savings.industry")
        - u.now("savings.prices.industry")
        - u.now("raises.industry")
        - u.now("investment.ai.industry")
    ),
    "savings.total": lambda u: u.now("savings.industry").sum(axis=1),
    "savings.prices.total": lambda u: u.now("savings.prices.industry").sum(axis=1),
    "savings.raises.total": lambda u: u.now("raises.industry").sum(axis=1),
    "savings.investment.total": lambda u: u.now("investment.ai.industry").sum(axis=1),
    "savings.kept.total": lambda u: u.now("savings.kept.industry").sum(axis=1),
    "ai_spending.total": lambda u: u.now("ai_spending.industry").sum(axis=1),
    "dividends.total": dividends,
    "dividends.households.total": lambda u: (
        u.now("dividends.total") * (1 - u.parameter("dividends.foreign_share"))
    ),
    "payments.total": lambda u: policy_revenue(u) * TO_ADULTS,
    "wage_subsidy.total": lambda u: policy_revenue(u) * TO_FIRMS,
    "income.private.total": lambda u: np.full(
        QUARTERS, u.data("households.hh_private_income") @ u.data("households.hh_weight")
    ),
    "income.own_rent.total": lambda u: np.full(
        QUARTERS, u.data("households.hh_own_rent") @ u.data("households.hh_weight")
    ),
    "payments.debt.total": lambda u: np.full(
        QUARTERS, u.data("households.hh_min_debt_payment") @ u.data("households.hh_weight")
    ),
    "taxes.total": lambda u: (
        u.now("taxes.federal.total") + u.now("taxes.state.total") + u.now("taxes.payroll.total")
    ),
    "taxes.corporate.total": lambda u: corporate_tax(u).sum(axis=1),
    "taxes.production.total": lambda u: production_tax(u).sum(axis=1),
    "income.disposable.total": lambda u: (
        u.now("wages.total")
        + u.now("dividends.households.total")
        + u.now("income.private.total")
        + u.now("income.own_rent.total")
        + u.now("income.other_means.total")
        - u.now("payments.debt.total")
        - u.now("payments.plans.total")
        + u.now("benefits.total")
        + u.now("payments.total")
        - u.now("taxes.total")
    ),
    "spending.total": lambda u: u.now("spending.category").sum(axis=1),
    "government.purchases.total": lambda u: at_market_prices(
        u, u.data("economy.final_demand")[:, 2]
    ),
    "investment.total": lambda u: at_market_prices(u, investment(u)),
    "trade.exports.total": lambda u: (
        u.now("prices.industry") @ u.data("economy.final_demand")[:, 3]
    ),
    "trade.imports.total": imports,
    "balances.households_savings": lambda u: (
        u.before("balances.households_savings")
        + u.now("income.disposable.total")
        - u.now("spending.total")
        + u.now("balances.households_debt")
        - u.before("balances.households_debt")
        + u.now("balances.households_arrears")
        - u.before("balances.households_arrears")
    ),
    "balances.firms": lambda u: (
        u.before("balances.firms")
        + u.now("profits.industry").sum(axis=1)
        - u.now("taxes.corporate.total")
        - u.now("dividends.total")
        - u.now("income.private.total")
        - u.now("income.own_rent.total")
        - u.now("income.other_means.total")
        + u.now("payments.debt.total")
        + u.now("payments.plans.total")
        - u.now("investment.total")
    ),
    "profits.total": lambda u: u.now("profits.industry").sum(axis=1),
    "freed_jobs.total": lambda u: (u.now("freed_hours.occupation") / u.data("labour.hours")).sum(
        axis=1
    ),
    "balances.government_debt": lambda u: (
        u.before("balances.government_debt") + u.now("government.deficit.total")
    ),
    "government.deficit.total": lambda u: (
        u.now("government.purchases.total")
        + u.now("benefits.total")
        + u.now("payments.total")
        + u.now("wage_subsidy.total")
        - u.now("taxes.total")
        - u.now("taxes.corporate.total")
        - u.now("taxes.ai.total")
        - u.now("taxes.production.total")
    ),
    "balances.rest_of_world": lambda u: (
        u.before("balances.rest_of_world")
        + u.now("trade.imports.total")
        + u.now("dividends.total")
        - u.now("dividends.households.total")
        - u.now("trade.exports.total")
    ),
}
# These depend on who is in which job and household, not only on totals. `test_measures.py`
# recomputes them person by person, and the tests of each engine check what moves them.
FROM_RECORDS = {
    "income.other_means.total",
    *(set(MEASURES) | set(SUMMARIES)) - set(FORMULAS),
    "layoffs.industry",
    "openings.total",
}


def economy_with_imports() -> Snapshot:
    """Four records for each household, so that even rare events happen to somebody.

    Half the households save $400 of rent by owning, and every household pays $50 on debts.
    That half gets $40 from sources surveys miss, and the others pay $25 towards it.
    Workers save 0.4% of wages in retirement plans and employers add 0.3% of pay.
    """
    plain = toy_snapshot(copies=4)
    economy = dataclasses.replace(plain.economy, import_share=np.full(3, 0.1), A_dom=0.9 * toy.A)
    n = plain.households.hh_weight.size
    homes = dataclasses.replace(
        plain.households,
        hh_own_rent=400.0 * (np.arange(n) % 2),
        hh_other_means=np.where(np.arange(n) % 2, 40.0, -25.0),
        hh_min_debt_payment=np.full(n, 50.0),
        hh_plan_own=np.full(n, 0.004),
        hh_plan_employer=np.full(n, 0.003),
    )
    return dataclasses.replace(plain, economy=economy, households=homes)


def declared_inputs(family: str) -> set[str]:
    """What the trace says a number uses, without keys."""
    inputs = GRAPH.nodes[family].inputs
    return {re.sub(r"\.(\*|\{\w+\})", "", name) for name in inputs}


EVENTFUL = eventful_run(QUARTERS + 1, economy_with_imports()).scenario


@pytest.mark.parametrize("family", sorted(FORMULAS))
def test_formulas_use_the_inputs_shown_and_give_the_number_shown(family: str) -> None:
    used = Used(EVENTFUL, economy_with_imports())
    expected = FORMULAS[family](used)
    np.testing.assert_allclose(EVENTFUL[family][1:], expected, rtol=1e-9, atol=0.01)
    assert used.names == declared_inputs(family)


def test_the_run_behind_the_formulas_has_everything_happening() -> None:
    for family, values in EVENTFUL.items():
        if not family.startswith(("taxes.federal", "taxes.state", "displaced")):  # no income tax
            assert (values[-1] != 0).any(), family
    assert EVENTFUL["displaced.paths"][-1].sum() > 0
    assert EVENTFUL["trade.imports.total"].min() > 1e6


def test_every_number_is_checked_one_way_or_the_other() -> None:
    assert {*FORMULAS, *FROM_RECORDS} == {template.family for template in COMPUTED}
    assert not FROM_RECORDS & set(FORMULAS)


# --- does anything else change the numbers on screen? ---


@lru_cache
def sources_at_start(family: str) -> set[str]:
    """Every source behind a number in the first quarter, according to the trace."""
    found, pending = set(), {(GRAPH.nodes[family].id_pattern.replace("{", "").replace("}", ""), 0)}
    while pending:
        step = pending.pop()
        if step not in found:
            found.add(step)
            pending |= set(t.inputs_at(GRAPH, *step))
    return {name for name, _ in found}


CHANGEABLE = [
    (group.name, name)
    for group in dataclasses.fields(Snapshot)
    if group.name != "meta"
    for name, spec in array_specs(getattr(SNAPSHOT, group.name)).items()
    if spec.unit not in (Unit.CODE, Unit.FLAG)
]


def nudged(group: str, name: str) -> Snapshot:
    """The toy economy with one array a little different."""
    bundle = getattr(SNAPSHOT, group)
    values = getattr(bundle, name)
    if name == "hh_budget_shares":
        changed = 0.99 * values + 0.01 / values.shape[1]
    elif name == "A":
        changed = values + 0.01 * values  # cutting it would leave less than home suppliers sell
    elif isinstance(values, SparseMatrix):
        changed = dataclasses.replace(values, values=values.values * 0.99)
    elif name == "kappa_high":
        changed = values * 1.01  # cutting it would put it below the central value
    elif values.dtype == np.float64:
        changed = values * 0.99
    else:
        changed = np.where(values > 1, values - 1, values)
    return dataclasses.replace(SNAPSHOT, **{group: dataclasses.replace(bundle, **{name: changed})})


START = eventful_run(1)


@pytest.mark.parametrize(("group", "name"), CHANGEABLE, ids=lambda value: str(value))
def test_whatever_changes_a_number_is_shown_as_one_of_its_sources(group: str, name: str) -> None:
    values = eventful_run(1, nudged(group, name))
    moved = [
        family
        for family, before in START.scenario.items()
        if not np.allclose(values.scenario[family], before, rtol=1e-9, atol=1e-3)
    ]
    source = f"data.{group}.{name.lower()}"
    assert [family for family in moved if source not in sources_at_start(family)] == []


# --- storage ---


def test_values_file_round_trips() -> None:
    result = eventful_run(3)
    packed = t.to_npz(result)
    assert packed == t.to_npz(result)
    with np.load(io.BytesIO(packed), allow_pickle=False) as stored:
        for view in ("baseline", "scenario", "diff"):
            for name, values in getattr(result, view).items():
                assert stored[f"{view}/{name}"].dtype == np.float32
                np.testing.assert_allclose(stored[f"{view}/{name}"], values, rtol=1e-6)
        about = json.loads(str(stored["about"]))
        assert len(stored.files) == 1 + 3 * len(result.baseline)
    assert about["seed"] == 1
    assert about["scenario_hash"] == result.scenario_hash
    assert about["versions"]["data"] == "2024.1"


def test_values_are_found_by_node_id() -> None:
    result = run(SNAPSHOT, toy_scenario(horizon_quarters=2), PARAMS, seed=1)
    values = t.RunValues(result, META, GRAPH)
    output = result.baseline["output.industry"]
    assert values.value("output.industry.factory", "baseline", 1) == output[1, 1]
    assert values.value("unemployment.rate", "diff", 0) == result.diff["unemployment.rate"][0]
    assert values.value("output.base_year.industry.farm", "diff", 0) == 0.0
    assert values.label("output.industry.factory") == "Output of Factory"
    with pytest.raises(t.TraceError, match="mining"):
        values.value("output.industry.mining", "baseline", 0)


# --- one group of households at a time ---

CONTEXT = RunContext(SNAPSHOT, toy_scenario(horizon_quarters=3), PARAMS, seed=1)
SLICEABLE = [
    "employment.industry.services",
    "employment.occupation.clerks",
    "employment.total",
    "unemployment.total",
    "taxes.total",
    "wages.industry.factory",
    "wages.total",
    "income.disposable.total",
    "spending.category.groceries",
    "balances.households_savings",
]


@pytest.mark.parametrize("node_id", SLICEABLE)
def test_slices_reproduce_the_stored_number(node_id: str) -> None:
    result = run(SNAPSHOT, CONTEXT.scenario, PARAMS, seed=1)
    stored = t.RunValues(result, META, GRAPH).value(node_id, "scenario", 2)
    parts = [explain_slice(node_id, HouseholdGroup(state=s), CONTEXT, 2) for s in ("39", "06")]
    assert all(part.total == stored for part in parts)  # bit for bit
    assert sum(part.value for part in parts) == pytest.approx(stored, abs=1)
    assert all(0 < part.value < stored for part in parts)


def test_slices_can_combine_conditions() -> None:
    richest = HouseholdGroup(state="39", income_fifth=5)
    everyone = explain_slice("income.disposable.total", HouseholdGroup(), CONTEXT, 0)
    some = explain_slice("income.disposable.total", richest, CONTEXT, 0)
    households = SNAPSHOT.households
    chosen = (households.hh_state == 0) & (households.hh_income_fifth == 5)
    assert some.households == pytest.approx(households.hh_weight[chosen].sum())
    assert 0 < some.value < everyone.value == everyone.total


def test_slices_work_for_the_baseline_too() -> None:
    context = dataclasses.replace(CONTEXT, scenario=baseline_of(CONTEXT.scenario))
    assert explain_slice("wages.total", HouseholdGroup(), context, 1).value > 0


def test_slices_refuse_what_they_cannot_split() -> None:
    with pytest.raises(t.TraceError, match=r"prices\.industry"):
        explain_slice("prices.industry.farm", HouseholdGroup(), CONTEXT, 0)
    with pytest.raises(t.TraceError, match="mining"):
        explain_slice("wages.industry.mining", HouseholdGroup(), CONTEXT, 0)
    with pytest.raises(t.TraceError, match="48"):
        explain_slice("wages.total", HouseholdGroup(state="48"), CONTEXT, 0)
    with pytest.raises(t.TraceError, match="quarter"):
        explain_slice("wages.total", HouseholdGroup(), CONTEXT, 3)
