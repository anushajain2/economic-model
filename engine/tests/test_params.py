import pytest
from ripple_engine.params import build_params
from ripple_engine.scenario import ScenarioError
from ripple_engine.types import Registry, UnknownParameterError

from tests.fixtures.toy.snapshot import TOY_REGISTRY, toy_scenario


def test_defaults_come_from_the_registry() -> None:
    params = build_params(TOY_REGISTRY, toy_scenario())
    assert params["prices.adjustment_speed"] == 0.5
    with pytest.raises(UnknownParameterError, match=r"prices\.missing"):
        params["prices.missing"]


def test_params_remember_which_values_are_placeholders() -> None:
    params = build_params(TOY_REGISTRY, toy_scenario())
    assert params.placeholders == {"prices.adjustment_speed", "imports.price_response"}


def with_slider(path: str) -> Registry:
    entry = TOY_REGISTRY.get("prices.adjustment_speed").model_dump() | {"slider": path}
    return Registry.model_validate([entry])


def test_scenario_controls_override_defaults_and_draws_override_both() -> None:
    registry = with_slider("ai.ai_cost_scale")
    scenario = toy_scenario(ai=toy_scenario().ai.model_dump() | {"ai_cost_scale": 0.75})
    speed = "prices.adjustment_speed"
    assert build_params(registry, scenario)[speed] == 0.75
    assert build_params(registry, scenario, {speed: 0.3})[speed] == 0.3


@pytest.mark.parametrize("path", ["ai.missing", "label", "ai"])
def test_controls_must_point_at_a_number(path: str) -> None:
    with pytest.raises(ScenarioError, match=path):
        build_params(with_slider(path), toy_scenario())


def test_draws_must_be_known_and_in_range() -> None:
    scenario = toy_scenario()
    with pytest.raises(UnknownParameterError):
        build_params(TOY_REGISTRY, scenario, {"prices.missing": 1.0})
    for draw in ({"prices.adjustment_speed": 0.1}, {"tax.corporate_rate": 0.3}):
        with pytest.raises(ValueError, match=next(iter(draw))):
            build_params(TOY_REGISTRY, scenario, draw)
