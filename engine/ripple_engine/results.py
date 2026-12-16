"""What people are shown about a scenario: headlines, ranges, causes and what matters most.

The website and the command line both use these files, so they always show the same numbers.
"""

import io
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ripple_engine.conventions import MIDDLE_FIFTH, NOISE_SEEDS, FloatArray
from ripple_engine.decompose import CHANNEL_LABELS, channel_effects
from ripple_engine.nodes import COMPUTED
from ripple_engine.params import build_params
from ripple_engine.run import run
from ripple_engine.scenario import Scenario, to_url_token
from ripple_engine.sensitivity import rank_drivers
from ripple_engine.trace import View, to_npz
from ripple_engine.types import Registry, RunResult, Snapshot
from ripple_engine.uncertainty import (
    DRIVER_LABELS,
    HEADLINES,
    Ensemble,
    ensemble,
    likely_range,
    noise,
    outside,
    plan_runs,
)

RESULT, VALUES = "result.json", "values.npz"
_TILES = "tiles"
_UNITS = {template.family: template.unit for template in COMPUTED}


@dataclass(frozen=True)
class Tile:
    """One headline. family, place: the number behind it. when: the last quarter, or the one
    with the highest value. view: the change caused by the scenario, or the level it reaches."""

    name: str
    label: str
    family: str
    key: str = ""
    place: int | None = None
    view: View = "diff"
    when: Literal["last", "peak"] = "last"

    @property
    def node_id(self) -> str:
        return f"{self.family}.{self.key}" if self.key else self.family

    def series(self, result: RunResult, view: View | None = None) -> FloatArray:
        values: FloatArray = getattr(result, view or self.view)[self.family]
        return values if self.place is None else values[:, self.place]

    def quarter(self, result: RunResult) -> int:
        series = self.series(result)
        return int(series.argmax()) if self.when == "peak" else len(series) - 1


TILES = (
    Tile("ai_work", "Work AI takes on", "freed_jobs.total"),
    Tile("jobs", "Change in jobs", "employment.total"),
    Tile(
        "unemployment", "Highest unemployment rate", "unemployment.rate",
        view="scenario", when="peak",
    ),
    Tile(
        "income", "Change in a typical household's income, after prices", "income.real.fifth",
        key=str(MIDDLE_FIFTH + 1), place=MIDDLE_FIFTH,
    ),
    Tile("profits", "Change in company profits", "profits.total"),
    Tile("deficit", "Change in the government deficit", "government.deficit.total"),
)  # fmt: skip


def tile_values(result: RunResult) -> FloatArray:
    """The headlines of one run, in the order of `TILES`."""
    return np.array([tile.series(result)[tile.quarter(result)] for tile in TILES])


# --- the steps, which a browser shares out between workers ---


def central(snapshot: Snapshot, registry: Registry, scenario: Scenario) -> RunResult:
    """The run with every uncertain input at its central value."""
    return run(snapshot, scenario, build_params(registry, scenario), scenario.uncertainty.seed)


def part(
    snapshot: Snapshot, registry: Registry, scenario: Scenario, numbers: Sequence[int]
) -> Ensemble:
    """Some of the scenario's uncertainty runs."""
    plan = plan_runs(registry, scenario.uncertainty.runs, scenario.uncertainty.seed)

    def tiles(result: RunResult) -> dict[str, FloatArray]:
        return {_TILES: tile_values(result)}

    return ensemble(snapshot, registry, scenario, plan, numbers, also=tiles)


def chance(
    snapshot: Snapshot, registry: Registry, scenario: Scenario, runs: Ensemble
) -> dict[str, float]:
    """How far each headline moves when only the random numbers change, as a share of its
    likely range: the spread of the central run over `NOISE_SEEDS` seeds."""
    params, first = build_params(registry, scenario), scenario.uncertainty.seed
    by_seed = [
        tile_values(run(snapshot, scenario, params, first + one)) for one in range(NOISE_SEEDS)
    ]
    shares = noise(np.array(by_seed), runs.effects[_TILES])
    return {tile.name: float(share) for tile, share in zip(TILES, shares, strict=True)}


def causes(
    snapshot: Snapshot,
    registry: Registry,
    scenario: Scenario,
    result: RunResult,
    orders: Iterable[Sequence[str]] | None = None,
) -> dict[str, dict[str, float]]:
    """How much each kind of effect adds to each headline's change from the baseline.

    Invariant: a headline's parts add up to its change, in the quarter it is shown for.
    """
    found = channel_effects(
        snapshot,
        scenario,
        build_params(registry, scenario),
        scenario.uncertainty.seed,
        orders,
        keep=sorted({tile.family for tile in TILES}),
    )

    def share(tile: Tile, values: Mapping[str, FloatArray]) -> float:
        of_family = values[tile.family]
        series = of_family if tile.place is None else of_family[:, tile.place]
        return float(series[tile.quarter(result)])

    return {
        tile.name: {channel: share(tile, values) for channel, values in found.items()}
        for tile in TILES
    }


def enough(runs: Ensemble) -> bool:
    """Whether there are enough runs to tell the inputs apart."""
    return len(runs.draws) > 1 + len(runs.drivers)


def drivers(registry: Registry, runs: Ensemble) -> dict[str, Any]:
    """The assumptions that move each headline most."""
    labels = {entry.id: entry.label for entry in registry.root} | DRIVER_LABELS
    found = {}
    for place, tile in enumerate(TILES):
        ranking = rank_drivers(runs.drivers, runs.draws, runs.effects[_TILES][:, place])
        found[tile.name] = {
            "method": ranking.method,
            "fit": ranking.fit,
            "top": [
                {"id": one.driver, "label": labels[one.driver], "effect": one.effect}
                for one in ranking.top
            ],
        }
    return found


# --- the files ---


def describe(
    snapshot: Snapshot,
    scenario: Scenario,
    result: RunResult,
    runs: Ensemble | None = None,
    parts: Mapping[str, Mapping[str, float]] | None = None,
    top: Mapping[str, Any] | None = None,
    by_chance: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """`result.json`. Without uncertainty runs the ranges are null, and the app says so.

    placeholder: whether any number behind the result is made up.
    """
    middle = tile_values(result)
    low, high, beyond = (None,) * len(TILES), (None,) * len(TILES), (False,) * len(TILES)
    if runs is not None:
        values = runs.effects[_TILES]
        low, high = likely_range(values).tolist()
        beyond = outside(middle, values).tolist()
    tiles = []
    for place, tile in enumerate(TILES):
        quarter = tile.quarter(result)
        tiles.append(
            {
                "name": tile.name,
                "label": tile.label,
                "id": tile.node_id,
                "unit": _UNITS[tile.family],
                "view": tile.view,
                "quarter": quarter,
                "central": float(middle[place]),
                "low": low[place],
                "high": high[place],
                "outside": beyond[place],
                "baseline": float(tile.series(result, "baseline")[quarter]),
            }
        )
    return {
        "scenario": scenario.model_dump(mode="json"),
        "token": to_url_token(scenario),
        "hash": result.scenario_hash,
        "versions": result.versions.model_dump(),
        "seed": result.seed,
        "runs": 0 if runs is None else len(runs.draws),
        "placeholder": snapshot.meta.placeholder,
        "noise": by_chance,
        "tiles": tiles,
        "causes": parts,
        "cause_labels": dict(CHANNEL_LABELS),
        "drivers": top,
    }


def values_file(result: RunResult, runs: Ensemble | None = None) -> bytes:
    """`values.npz`: every number of the central run, plus `low/` and `high/` for headlines."""
    content = to_npz(result)
    if runs is None:
        return content
    with np.load(io.BytesIO(content), allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    for name in HEADLINES:
        ends = likely_range(runs.effects[name])
        for end, values in zip(("low", "high"), ends, strict=True):
            arrays[f"{end}/{name}"] = values.astype(np.float32)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, allow_pickle=False, **arrays)
    return buffer.getvalue()


def to_text(description: Mapping[str, Any]) -> str:
    """Strict JSON: numbers that JSON can't hold are an error, not `NaN`."""
    return json.dumps(description, indent=1, allow_nan=False) + "\n"
