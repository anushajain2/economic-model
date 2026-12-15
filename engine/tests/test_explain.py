import dataclasses
import json
from collections.abc import Mapping

import numpy as np
import pytest
from ripple_engine import explain as e
from ripple_engine.conventions import Unit
from ripple_engine.evidence import appeals_to_evidence
from ripple_engine.nodes import engine_graph
from ripple_engine.run import run
from ripple_engine.trace import RunValues
from ripple_engine.types import Series

from tests.fixtures.toy.snapshot import TOY_REGISTRY, toy_params, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot()
GRAPH = engine_graph(TOY_REGISTRY)
PLAIN = run(SNAPSHOT, toy_scenario(horizon_quarters=2), toy_params(), seed=1)


def changed(changes: Mapping[str, object]) -> RunValues:
    """The toy run with made-up changes added to the scenario in its last quarter."""
    scenario = {name: value.copy() for name, value in PLAIN.baseline.items()}
    for name, change in changes.items():
        scenario[name][-1] += change
    after = Series(scenario)
    result = dataclasses.replace(PLAIN, scenario=after, diff=after - PLAIN.baseline)
    return RunValues(result, SNAPSHOT.meta, GRAPH)


WAGES_FALL = changed(
    {
        "wages.total": -5e6,
        "wages.industry": np.array([1e5, -2e6, -3.1e6]),
        "income.disposable.total": -4e6,
        "taxes.total": -1e6,
    }
)


def subgraph(
    node_id: str = "wages.total", values: RunValues = WAGES_FALL, **more: int
) -> e.Subgraph:
    return e.subgraph_for_narration(GRAPH, values, node_id, 1, **more)


def node(key: str, label: str, value: float) -> e.NarrationNode:
    return e.NarrationNode(key, f"test.{key}", label, Unit.COUNT, "a formula", value)


RETAIL = e.Subgraph(
    result=node("n3", "Retail jobs", -120_000.0),
    inputs=(node("n7", "Spending by affected households", -2e9),),
    assumptions=(),
    kind="computed",
    causal=True,
)


# --- choosing what to explain ---


def test_biggest_changes_come_first() -> None:
    chosen = subgraph(top_causes=2)
    assert [n.id for n in chosen.inputs] == ["wages.industry.services", "wages.industry.factory"]
    assert [n.label for n in chosen.inputs] == ["Wages paid in Services", "Wages paid in Factory"]
    assert chosen.result.value == -5e6


def test_inputs_that_did_not_change_are_left_out() -> None:
    chosen = subgraph("income.disposable.total")
    assert [n.id for n in chosen.inputs] == ["wages.total", "taxes.total"]


def test_each_kind_of_input_gets_a_turn() -> None:
    values = changed(
        {
            "unemployment.rate": 0.01,
            "profits.industry": np.array([-3.0e6, -2.0e6, -1.0e6]),
            "output.industry": np.array([-9.0e6, -8.0e6, -7.0e6]),
            "wages.industry": np.array([-1e6, 0.0, 0.0]),
        }
    )
    chosen = subgraph("profits.industry.farm", values, top_causes=3)
    assert {n.id for n in chosen.inputs} == {"output.industry.farm", "wages.industry.farm"}


def test_last_quarter_inputs_use_last_quarters_change() -> None:
    values = changed({"dividends.total": 1e6, "profits.industry": np.array([5e6, 0.0, 0.0])})
    assert subgraph("dividends.total", values).inputs == ()  # profits moved only this quarter


def test_assumptions_are_the_nearest_ones() -> None:
    chosen = subgraph("income.disposable.total", top_assumptions=1)
    assert [n.id for n in chosen.assumptions] == ["parameter.dividends.foreign_share"]
    assert len(subgraph("profits.industry.farm").assumptions) == 2


def test_assumptions_that_matter_most_come_first() -> None:
    usual = [n.id for n in subgraph("income.disposable.total", top_assumptions=99).assumptions]
    chosen = subgraph("income.disposable.total", top_assumptions=2, influential=usual[:0:-1])
    assert [n.id for n in chosen.assumptions] == [usual[-1], usual[-2]]


def test_contributions_decide_the_order_and_allow_because() -> None:
    contributions = {"wages.industry.farm": 9.0, "wages.industry.factory": -10.0}
    chosen = e.subgraph_for_narration(
        GRAPH, WAGES_FALL, "wages.total", 1, contributions=contributions
    )
    assert [n.id for n in chosen.inputs] == ["wages.industry.factory", "wages.industry.farm"]
    assert chosen.causal
    assert "because" in e.narrate(chosen, None).text
    assert "because" not in e.narrate(subgraph(), None).text


# --- checking text ---

GOOD = "Retail jobs fell {{n3}} because spending by affected households fell {{n7}}."


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        "Retail jobs fell by {{n3}} in a single year.",
    ],
)
def test_accepts(text: str) -> None:
    assert e.check_narration(text, RETAIL) == e.CheckResult(ok=True, reason=None)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Retail jobs fell 120,000 because spending fell {{n7}}.", "digit"),
        ("Retail jobs fell {{n3}} by 2031.", "digit"),
        ("Retail jobs fell {{n3}}, or ½ of them.", "digit"),
        ("Retail jobs fell {{n3}}, about half a million.", "number word"),
        ("Retail jobs fell {{n3}}, around twenty in each shop.", "number word"),
        ("Retail jobs fell {{n3}}% because of spending.", "symbol"),
        ("Retail jobs fell ${{n3}}.", "symbol"),
        ("Retail jobs fell {{n9}}.", "n9"),
        ("Retail jobs fell {{n3}.", "placeholder"),
        ("Retail jobs fell {{n3}}, as studies show.", "evidence"),
        ("Retail jobs rose {{n3}}.", "direction"),
        ("Retail jobs fell {{n3}} because spending increased {{n7}}.", "direction"),
        ("Retail jobs fell {{n3}} " + "and so on " * 60, "words"),
        ("   ", "empty"),
    ],
)
def test_rejects(text: str, reason: str) -> None:
    result = e.check_narration(text, RETAIL)
    assert not result.ok
    assert result.reason is not None
    assert reason in result.reason


def test_word_limit_is_exact() -> None:
    text = "Retail jobs fell {{n3}} " + " ".join(["so"] * 116)
    assert e.check_narration(text, RETAIL).ok
    assert not e.check_narration(text + " so", RETAIL).ok


def test_cause_words_need_measured_causes() -> None:
    unmeasured = dataclasses.replace(RETAIL, causal=False)
    for text in (GOOD, "Retail jobs fell {{n3}} due to spending."):
        result = e.check_narration(text, unmeasured)
        assert not result.ok
        assert "cause" in str(result.reason)


def test_names_containing_numbers_are_allowed() -> None:
    grade = node("n3", "Grade 12 teachers", -5.0)
    graph = dataclasses.replace(RETAIL, result=grade)
    assert e.check_narration("Grade 12 teachers fell {{n3}}.", graph).ok
    assert not e.check_narration("Grade 12 teachers fell {{n3}} in 12 states.", graph).ok


@pytest.mark.parametrize(
    "text",
    ["Studies show it.", "Research shows it.", "according to BLS", "a survey found", "The report"],
)
def test_outside_evidence_is_spotted(text: str) -> None:
    assert appeals_to_evidence(text)


def test_ordinary_sentences_are_not_outside_evidence() -> None:
    assert not appeals_to_evidence("With less in savings, the family cuts eating out first.")


# --- writing text ---


class FakeModel:
    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, object]] = []

    def complete(self, request: dict[str, object]) -> str:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_good_text_from_a_model_is_used() -> None:
    assert e.narrate(RETAIL, FakeModel(GOOD)) == e.Narration(GOOD, "model")


def test_the_model_never_sees_a_value() -> None:
    model = FakeModel(GOOD)
    e.narrate(RETAIL, model)
    sent = json.dumps(model.requests[0])
    assert "{{n3}}" in sent
    assert "Retail jobs" in sent
    assert "fell" in sent  # the direction, so the model can't guess it wrong
    assert "120" not in sent
    assert "2000000000" not in sent


def test_bad_text_gets_one_retry_with_the_reason() -> None:
    model = FakeModel("Retail jobs fell 5.", GOOD)
    assert e.narrate(RETAIL, model).source == "model"
    assert "digit" in str(model.requests[1]["problem"])


def test_two_bad_replies_fall_back_to_a_template() -> None:
    model = FakeModel("fell 5", "fell 6", GOOD)
    assert e.narrate(RETAIL, model) == e.narrate(RETAIL, None)
    assert len(model.requests) == 2


def test_an_unavailable_model_falls_back_to_a_template() -> None:
    result = e.narrate(RETAIL, FakeModel(e.ModelUnavailableError("offline")))
    assert result.source == "template"


def test_templates_always_pass_the_check() -> None:
    for values in (WAGES_FALL, RunValues(PLAIN, SNAPSHOT.meta, GRAPH)):
        ids = [*values.node_ids(), *(n.id_pattern for n in GRAPH.leaves())]
        for node_id in ids:
            chosen = subgraph(node_id, values)
            text = e.narrate(chosen, None).text
            assert e.check_narration(text, chosen).ok, (node_id, text)


def test_template_reads_like_a_sentence() -> None:
    chosen = subgraph(top_causes=2)
    assert e.narrate(chosen, None).text.startswith(
        "Total wages fell by {{n1}}. This is worked out from wages paid in Services, which fell "
        "by {{n2}}, and wages paid in Factory, which fell by {{n3}}."
    )
    assert e.explain(chosen, None).startswith(
        "Total wages fell by $5 million. This is worked out from wages paid in Services, which "
        "fell by $3.1 million,"
    )


def test_no_change_says_so() -> None:
    text = e.narrate(subgraph(values=changed({})), None).text
    assert text.startswith("Total wages: no change from the baseline.")


def test_rounding_noise_is_not_a_change() -> None:
    text = e.narrate(subgraph(values=changed({"wages.total": 1e-4})), None).text
    assert "no change" in text


@pytest.mark.parametrize("kind", ["computed", "data", "trial", "reasoning", "assumption"])
def test_every_kind_has_a_template(kind: e.Kind) -> None:
    graph = dataclasses.replace(RETAIL, kind=kind)
    text = e.narrate(graph, None).text
    assert "Retail jobs" in text
    assert e.check_narration(text, graph).ok


# --- putting the numbers in ---


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (123_456.0, Unit.COUNT, "123,000"),
        (999_999.0, Unit.COUNT, "1 million"),
        (12.345, Unit.COUNT, "12.3"),
        (0.0, Unit.COUNT, "0"),
        (36_471_724.0, Unit.DOLLARS_PER_QUARTER, "$36.5 million"),
        (2.5e12, Unit.DOLLARS, "$2.5 trillion"),
        (999.6e6, Unit.DOLLARS, "$1 billion"),
        (850.0, Unit.DOLLARS_PER_QUARTER, "$850"),
        (0.0123, Unit.FRACTION, "1.23 percentage points"),
        (0.05, Unit.PRICE_INDEX, "5% of the base-year level"),
        (520.0, Unit.HOURS_PER_QUARTER, "520 hours"),
    ],
)
def test_number_formats(value: float, unit: Unit, expected: str) -> None:
    assert e.fill_placeholders("{{n1}}", {"n1": value}, {"n1": unit}) == expected


def test_ranges_use_two_figures() -> None:
    values, units = {"n1": 123_456.0}, {"n1": Unit.COUNT}
    assert e.fill_placeholders("{{n1}}", values, units, figures=2) == "120,000"


def test_missing_values_are_an_error() -> None:
    with pytest.raises(KeyError):
        e.fill_placeholders("{{n2}}", {"n1": 1.0}, {"n1": Unit.COUNT})
