import dataclasses
import io
import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from ripple_engine import io_model, stubs
from ripple_engine import trace as t
from ripple_engine.conventions import Status, Unit
from ripple_engine.measures import MEASURES, Population
from ripple_engine.nodes import COMPUTED, engine_graph
from ripple_engine.run import run
from ripple_engine.scenario import baseline_of
from ripple_engine.slices import HouseholdGroup, RunContext, explain_slice
from ripple_engine.state import base_year, initial_state
from ripple_engine.types import RunResult, Series, Snapshot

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


def run_with_price_changes(
    monkeypatch: pytest.MonkeyPatch, quarters: int = 3, snapshot: Snapshot = SNAPSHOT
) -> RunResult:
    """A run in which costs fall, so that prices, demand, output and profits all move."""

    def cheaper(freed: Any) -> stubs.CompanyResponse:
        return stubs.CompanyResponse(
            np.zeros_like(freed), np.array([0.0, -0.05, -0.1]), np.array([0.0, 2e5, 0.0])
        )

    monkeypatch.setattr(stubs, "company_response", cheaper)
    settings = scenario_dict()["ai"] | {"ai_cost_scale": 1.5}
    scenario = toy_scenario(horizon_quarters=quarters, ai=settings, policy={"ai_usage_tax": 0.1})
    return run(snapshot, scenario, PARAMS, seed=1)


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
    for template in COMPUTED:
        pending = {(template.id_pattern.replace("{", "").replace("}", ""), 19)}
        for _ in range(400):
            following = {
                step
                for node_id, quarter in pending
                for step in t.inputs_at(GRAPH, node_id, quarter)
            }
            assert all(quarter >= 0 for _, quarter in following)
            if not following:
                break
            pending = following
        else:
            pytest.fail(f"{template.id_pattern} never ends")


def test_stand_ins_and_placeholders_are_shown_as_assumptions() -> None:
    nodes = {node.id: node.template for node in t.chain(GRAPH, "taxes.total")}
    assert nodes["assumption.stand_in.households"].kind == "assumption"
    assert "stand-in" in nodes["assumption.stand_in.households"].label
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
    assert nodes["profits.industry.{industry}"]["start"] == ["data.economy.va"]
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
        return {"ai.spread": 1.0, "ai.ai_cost_scale": 1.5, "policy.ai_usage_tax": 0.1}[name]

    def ai_suppliers(self) -> Any:
        self.names.add("assumption.ai_suppliers")
        return np.array([0.0, 0.0, 1.0])

    def companies(self) -> stubs.CompanyResponse:
        self.names.add("assumption.stand_in.companies")
        return stubs.company_response(np.zeros((3, 2)))


def at_market_prices(u: Used, bought: Any) -> Any:
    """Total cost of real purchases, split between home and foreign sellers."""
    share = u.now("imports.share.industry")
    price = (1 - share) * u.now("prices.industry") + share * u.foreign_prices()
    return (price * bought).sum(axis=1)


def home_demand(u: Used) -> Any:
    final = u.data("economy.final_demand")
    at_home = u.now("demand.consumption.industry") + final[:, 2] + final[:, 1]
    at_home = at_home + u.companies().investment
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


def hours_per_output(u: Used) -> Any:
    """Hours AI does per dollar of output, by quarter, industry and occupation."""
    u.note("scenario.ai.overrides", "scenario.ai.evidence", "data.exposure.activity_status")
    rise = u.now("adoption.industry") - u.data("exposure.adoption_today")
    workers = u.data("labour.emp") / u.now("output.base_year.industry")[0][:, None]
    cost = u.data("exposure.ai_cost_share") * u.setting("ai.ai_cost_scale")
    worth_it = cost * (1 + u.setting("policy.ai_usage_tax")) < 1
    saved = u.now("exposure.occupation")[0] * worth_it
    return rise[:, :, None] * workers * u.data("labour.hours") * saved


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
    return np.tile(by_job, (3, 1))


def base_output(u: Used) -> Any:
    final = u.data("economy.final_demand")
    demand = (1 - u.data("economy.import_share")) * final[:, :3].sum(axis=1) + final[:, 3]
    return np.tile(np.linalg.solve(np.eye(3) - u.data("economy.A_dom"), demand), (3, 1))


def ai_per_output(u: Used) -> Any:
    hourly = u.data("labour.wage") / u.data("labour.hours")
    cost = hourly * u.data("exposure.ai_cost_share") * u.setting("ai.ai_cost_scale")
    return (hours_per_output(u) * cost).sum(axis=2)


def profits(u: Used) -> Any:
    home, every = u.data("economy.A_dom"), u.data("economy.A")
    price, output = u.now("prices.industry"), u.now("output.industry")
    unit_inputs = price @ home + u.foreign_prices() @ (every - home)
    ai = u.now("ai_spending.industry") * (1 + u.setting("policy.ai_usage_tax"))
    return output * (price - unit_inputs) - u.now("wages.industry") - ai


def imports(u: Used) -> Any:
    final = u.data("economy.final_demand")
    foreign_inputs = u.data("economy.A") - u.data("economy.A_dom")
    inputs = u.now("output.industry") @ (u.foreign_prices() @ foreign_inputs)
    bought = u.now("demand.consumption.industry") + final[:, 1] + final[:, 2]
    bought = bought + u.companies().investment
    share = u.now("imports.share.industry")
    ai_bought = u.now("ai_spending.industry").sum(axis=1) / u.now("prices.ai")
    ai_abroad = ai_bought * (share * u.foreign_prices() @ u.ai_suppliers())
    return inputs + ai_abroad + (share * u.foreign_prices() * bought).sum(axis=1)


FORMULAS: dict[str, Callable[[Used], Any]] = {
    "prices.target_change.industry": lambda u: np.tile(
        np.linalg.inv(np.eye(3) - u.data("economy.A_dom").T) @ u.companies().unit_cost_change,
        (3, 1),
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
    "ai_tax.total": lambda u: (
        u.now("ai_spending.industry").sum(axis=1) * u.setting("policy.ai_usage_tax")
    ),
    "prices.ai": ai_prices,
    "unemployment.rate": lambda u: (
        u.now("unemployment.total") / (u.now("unemployment.total") + u.now("employment.total"))
    ),
    "wages.total": lambda u: u.now("wages.industry").sum(axis=1),
    "profits.industry": profits,
    "dividends.total": lambda u: u.before("profits.industry") @ u.data("economy.payout"),
    "income.disposable.total": lambda u: (
        u.now("wages.total") + u.now("dividends.total") - u.now("taxes.total")
    ),
    "spending.total": lambda u: u.now("spending.category").sum(axis=1),
    "government.purchases.total": lambda u: at_market_prices(
        u, u.data("economy.final_demand")[:, 2]
    ),
    "investment.total": lambda u: at_market_prices(
        u, u.data("economy.final_demand")[:, 1] + u.companies().investment
    ),
    "trade.exports.total": lambda u: (
        u.now("prices.industry") @ u.data("economy.final_demand")[:, 3]
    ),
    "trade.imports.total": imports,
    "balances.households_savings": lambda u: (
        u.before("balances.households_savings")
        + u.now("income.disposable.total")
        - u.now("spending.total")
    ),
    "balances.firms": lambda u: (
        u.before("balances.firms")
        + u.now("profits.industry").sum(axis=1)
        - u.now("dividends.total")
        - u.now("investment.total")
    ),
    "balances.government_debt": lambda u: (
        u.before("balances.government_debt")
        + u.now("government.purchases.total")
        - u.now("taxes.total")
        - u.now("ai_tax.total")
    ),
    "balances.rest_of_world": lambda u: (
        u.before("balances.rest_of_world")
        + u.now("trade.imports.total")
        - u.now("trade.exports.total")
    ),
}
# These rest on a stand-in engine, so their real formulas arrive with that engine.
STAND_IN_FORMULAS: dict[str, Callable[[Used], Any]] = {
    "employment.industry": lambda u: u.before("employment.industry"),
    "employment.total": lambda u: u.now("employment.industry").sum(axis=1),
    "unemployment.total": lambda u: u.before("unemployment.total"),
    "spending.category": lambda u: u.before("spending.category"),
    "taxes.total": lambda u: np.full(3, 5e6),  # the base year's, worked out by hand
}


def economy_with_imports() -> Snapshot:
    economy = dataclasses.replace(SNAPSHOT.economy, import_share=np.full(3, 0.1), A_dom=0.9 * toy.A)
    return dataclasses.replace(SNAPSHOT, economy=economy)


def declared_inputs(family: str) -> set[str]:
    """What the trace says a number uses, without keys."""
    inputs = GRAPH.nodes[family].inputs
    return {re.sub(r"\.(\*|\{\w+\})", "", name) for name in inputs}


@pytest.mark.parametrize("family", sorted(FORMULAS | STAND_IN_FORMULAS))
def test_formulas_use_the_inputs_shown_and_give_the_number_shown(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = economy_with_imports()
    values = run_with_price_changes(monkeypatch, quarters=4, snapshot=snapshot).scenario
    assert (values["prices.industry"][-1] != 1).any()
    assert values["trade.imports.total"].min() > 1e6
    used = Used(values, snapshot)
    expected = (FORMULAS | STAND_IN_FORMULAS)[family](used)
    np.testing.assert_allclose(values[family][1:], expected, rtol=1e-9, atol=0.01)
    declared = declared_inputs(family)
    if family in STAND_IN_FORMULAS:
        declared = {name for name in declared if not name.startswith("assumption.stand_in")}
    assert used.names == declared


def test_every_number_has_its_formula_checked() -> None:
    checked = {*FORMULAS, *STAND_IN_FORMULAS, "wages.industry"}
    assert checked == {template.family for template in COMPUTED}


def test_wages_go_to_those_in_work_when_the_quarter_starts() -> None:
    """Every clerk loses their job during the quarter, but is still paid for it."""
    base = base_year(SNAPSHOT)
    before = initial_state(SNAPSHOT, base)
    clerks = (before.persons.occupation == 0) & (before.persons.status == Status.EMPLOYED)
    status = np.where(clerks, Status.UNEMPLOYED, before.persons.status)
    now = dataclasses.replace(before, persons=dataclasses.replace(before.persons, status=status))
    weights = SNAPSHOT.households.hh_weight
    quarter = Population(before, now, weights, base.person_weight)
    jobs, pay = SNAPSHOT.labour.emp, toy.HOURLY_WAGE * toy.HOURS
    np.testing.assert_allclose(MEASURES["wages.industry"](quarter), jobs @ pay)
    np.testing.assert_allclose(MEASURES["employment.industry"](quarter), jobs[:, 1])
    assert declared_inputs("wages.industry") == {
        "employment.industry@previous",
        "data.households.p_wage",
    }


# --- storage ---


def test_values_file_round_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_with_price_changes(monkeypatch)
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
    assert values.value("wages.total", "diff", 0) == 0.0
    assert values.label("output.industry.factory") == "Output of Factory"
    with pytest.raises(t.TraceError, match="mining"):
        values.value("output.industry.mining", "baseline", 0)


# --- one group of households at a time ---

CONTEXT = RunContext(SNAPSHOT, toy_scenario(horizon_quarters=3), PARAMS, seed=1)
SLICEABLE = [
    "employment.industry.services",
    "employment.total",
    "unemployment.total",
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
    assert 0 < parts[1].value < parts[0].value  # 60% of jobs are in the first state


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
    with pytest.raises(t.TraceError, match="48"):
        explain_slice("wages.total", HouseholdGroup(state="48"), CONTEXT, 0)
    with pytest.raises(t.TraceError, match="quarter"):
        explain_slice("wages.total", HouseholdGroup(), CONTEXT, 3)
