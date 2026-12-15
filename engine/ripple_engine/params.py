"""The parameter values used by one run. Engine code reads parameters only from here."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ripple_engine.scenario import Scenario, ScenarioError
from ripple_engine.types import Registry, UnknownParameterError


@dataclass(frozen=True)
class Params:
    """Values by parameter id, and which of them are still placeholders."""

    values: Mapping[str, float]
    placeholders: frozenset[str]

    def __getitem__(self, parameter_id: str) -> float:
        if parameter_id not in self.values:
            raise UnknownParameterError(f"no parameter called {parameter_id!r}")
        return self.values[parameter_id]


def build_params(
    registry: Registry, scenario: Scenario, draw: Mapping[str, float] | None = None
) -> Params:
    """Registry values, then the scenario's controls, then a draw for uncertainty runs.

    A parameter's `slider` is the dotted path of the scenario control that sets it.
    draw: values by parameter id; each must lie within its parameter's range.
    """
    values = {
        entry.id: entry.value if entry.slider is None else _control(scenario, entry.slider)
        for entry in registry.root
    }
    for parameter_id, value in sorted((draw or {}).items()):
        limits = registry.get(parameter_id).range
        if limits is None or not limits[0] <= value <= limits[1]:
            raise ValueError(f"{parameter_id} can't be drawn as {value}: its range is {limits}")
        values[parameter_id] = value
    placeholders = frozenset(entry.id for entry in registry.root if entry.placeholder)
    return Params(MappingProxyType(values), placeholders)


def _control(scenario: Scenario, path: str) -> float:
    value: object = scenario
    for name in path.split("."):
        value = getattr(value, name, None)
    if not isinstance(value, float):
        raise ScenarioError(f"{path} isn't a numeric scenario control")
    return value
