"""Run a scenario with its uncertainty runs shared out between processors."""

import os
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from ripple_engine import results
from ripple_engine.scenario import Scenario
from ripple_engine.types import Registry, Snapshot
from ripple_engine.uncertainty import Ensemble, join

_shared: dict[str, Any] = {}


def _share(snapshot: Snapshot, registry: Registry) -> None:
    _shared.update(snapshot=snapshot, registry=registry)


def _part(scenario: Scenario, numbers: Sequence[int]) -> Ensemble:
    return results.part(_shared["snapshot"], _shared["registry"], scenario, numbers)


def uncertainty_runs(
    snapshot: Snapshot, registry: Registry, scenario: Scenario, processes: int
) -> Ensemble:
    """Every planned run. The result doesn't depend on the number of processes."""
    numbers = range(scenario.uncertainty.runs)
    if processes == 1:
        return results.part(snapshot, registry, scenario, numbers)
    size = max(1, len(numbers) // (processes * 4))
    parts = [numbers[start : start + size] for start in range(0, len(numbers), size)]
    with ProcessPoolExecutor(
        processes, get_context("spawn"), initializer=_share, initargs=(snapshot, registry)
    ) as pool:
        return join(list(pool.map(_part, [scenario] * len(parts), parts)))


def run_scenario(
    snapshot: Snapshot,
    registry: Registry,
    scenario: Scenario,
    orders: Iterable[Sequence[str]] | None = None,
    processes: int | None = None,
    check_noise: bool = False,
) -> tuple[dict[str, Any], bytes]:
    """The contents of `result.json` and `values.npz`. orders: see `decompose`. check_noise:
    also measure how far chance alone moves each headline."""
    result = results.central(snapshot, registry, scenario)
    runs = uncertainty_runs(snapshot, registry, scenario, processes or os.cpu_count() or 1)
    description = results.describe(
        snapshot,
        scenario,
        result,
        runs,
        results.causes(snapshot, registry, scenario, result, orders),
        results.drivers(registry, runs) if results.enough(runs) else None,
        results.chance(snapshot, registry, scenario, runs) if check_noise else None,
    )
    return description, results.values_file(result, runs)


def write(folder: Path, description: dict[str, Any], values: bytes) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / results.RESULT).write_text(results.to_text(description))
    (folder / results.VALUES).write_bytes(values)
