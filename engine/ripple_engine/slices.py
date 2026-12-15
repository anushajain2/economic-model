"""Split a number by household group, by running the model again with the same seed."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ripple_engine.conventions import AreaType, HouseholdKind, Tenure
from ripple_engine.measures import MEASURES, Population
from ripple_engine.nodes import COMPUTED
from ripple_engine.params import Params
from ripple_engine.run import run_baseline, simulate_quarters
from ripple_engine.scenario import Scenario, baseline_of
from ripple_engine.setup import prepare
from ripple_engine.trace import TraceError, key_codes
from ripple_engine.types import BoolArray, Snapshot


@dataclass(frozen=True)
class RunContext:
    """What is needed to repeat a run exactly."""

    snapshot: Snapshot
    scenario: Scenario
    params: Params
    seed: int


@dataclass(frozen=True)
class HouseholdGroup:
    """Households matching every condition given; no conditions means everyone."""

    state: str | None = None
    kind: HouseholdKind | None = None
    tenure: Tenure | None = None
    area: AreaType | None = None
    income_fifth: int | None = None

    def matches(self, snapshot: Snapshot) -> BoolArray:
        """Which households belong, [H]."""
        data = snapshot.households
        states = [item.code for item in snapshot.meta.states]
        if self.state is not None and self.state not in states:
            raise TraceError(f"no state has the code {self.state}")
        conditions = (
            (data.hh_state, None if self.state is None else states.index(self.state)),
            (data.hh_kind, self.kind),
            (data.hh_tenure, self.tenure),
            (data.hh_area, self.area),
            (data.hh_income_fifth, self.income_fifth),
        )
        chosen = np.ones(data.hh_weight.size, dtype=np.bool_)
        for values, wanted in conditions:
            if wanted is not None:
                chosen &= values == wanted
        return chosen


@dataclass(frozen=True)
class Slice:
    """A group's part of a number, the whole number, and how many households are in the group."""

    value: float
    total: float
    households: float


def explain_slice(node_id: str, group: HouseholdGroup, context: RunContext, quarter: int) -> Slice:
    """One group's part of a total over households or people.

    Invariants: `total` equals the recorded value exactly; parts that cover everyone once add
    up to it, apart from rounding.
    """
    if not 0 <= quarter < context.scenario.horizon_quarters:
        raise TraceError(f"the run has no quarter {quarter}")
    measure = _measure(node_id, context.snapshot)
    snapshot = context.snapshot
    chosen = group.matches(snapshot)
    scenario, params, seed = context.scenario, context.params, context.seed
    normal = None
    if scenario != baseline_of(scenario):
        normal = run_baseline(snapshot, scenario, params, seed).quarters
    quarters = simulate_quarters(prepare(snapshot, scenario, params), seed, normal)
    population = next(item for item, _ in quarters if item.now.quarter == quarter)
    part = replace(
        population,
        weights=population.weights * chosen,
        person_weight=population.person_weight * chosen[snapshot.households.p_household],
    )
    return Slice(measure(part), measure(population), float(part.weights.sum()))


def _measure(node_id: str, snapshot: Snapshot) -> Callable[[Population], float]:
    """The function that computes one number, picking out its industry or category."""
    if node_id in MEASURES:
        return lambda population: float(MEASURES[node_id](population))
    family, _, code = node_id.rpartition(".")
    if family not in MEASURES:
        raise TraceError(f"{node_id} can't be split by household")
    key = next(template.key for template in COMPUTED if template.family == family)
    codes = key_codes(snapshot.meta)[str(key)]
    if code not in codes:
        raise TraceError(f"no {key} has the code {code}")
    place, _ = codes[code]
    return lambda population: float(np.asarray(MEASURES[family](population))[place])
