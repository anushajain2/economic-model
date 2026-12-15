"""What the website calls. Everything goes in and out as JSON text or bytes.

Several workers each hold a `Session`. One does the central run and the causes, all share the
uncertainty runs, and one puts the parts together.
"""

import io
import json
from collections.abc import Mapping, Sequence

import numpy as np

from ripple_engine import results
from ripple_engine.follow import follow_household
from ripple_engine.params import build_params
from ripple_engine.scenario import Scenario, from_url_token, scenario_hash, to_url_token
from ripple_engine.similar import Profile, similar_households
from ripple_engine.store import read_snapshot
from ripple_engine.subsample import subsample
from ripple_engine.types import Registry, RunResult
from ripple_engine.uncertainty import Ensemble, join, plan_runs


class Session:
    """The data and parameters, and the last central run."""

    def __init__(self, files: Mapping[str, bytes], registry: str, households: int) -> None:
        """files: a saved snapshot. households: run on at most this many."""
        self.snapshot = subsample(read_snapshot(files.__getitem__), households)
        self.registry = Registry.model_validate_json(registry)
        self._last: tuple[str, RunResult] | None = None

    def _central(self, scenario: Scenario) -> RunResult:
        wanted = scenario_hash(scenario)
        if self._last is None or self._last[0] != wanted:
            self._last = wanted, results.central(self.snapshot, self.registry, scenario)
        return self._last[1]

    def central(self, scenario: str) -> tuple[str, bytes]:
        """`result.json` and `values.npz` of the central run, without ranges."""
        read = Scenario.model_validate_json(scenario)
        result = self._central(read)
        description = results.describe(self.snapshot, read, result)
        return results.to_text(description), results.values_file(result)

    def part(self, scenario: str, numbers: Sequence[int]) -> bytes:
        """Some of the uncertainty runs, for `finish`."""
        read = Scenario.model_validate_json(scenario)
        return pack_part(results.part(self.snapshot, self.registry, read, list(numbers)))

    def causes(self, scenario: str) -> str:
        """What each kind of effect adds to each headline, in one fixed order."""
        read = Scenario.model_validate_json(scenario)
        found = results.causes(self.snapshot, self.registry, read, self._central(read))
        return results.to_text(found)

    def finish(self, scenario: str, parts: Sequence[bytes], causes: str) -> tuple[str, bytes]:
        """The finished `result.json` and `values.npz`, with ranges, causes and drivers."""
        read = Scenario.model_validate_json(scenario)
        result = self._central(read)
        names = plan_runs(self.registry, 1, read.uncertainty.seed).drivers
        runs = join([unpack_part(one, names) for one in parts])
        description = results.describe(
            self.snapshot,
            read,
            result,
            runs,
            json.loads(causes),
            results.drivers(self.registry, runs) if results.enough(runs) else None,
        )
        return results.to_text(description), results.values_file(result, runs)

    def similar(self, scenario: str, profile: str) -> str:
        """Households like the one described."""
        read = Scenario.model_validate_json(scenario)
        params = build_params(self.registry, read)
        wanted = Profile.model_validate_json(profile)
        return similar_households(self.snapshot, read, params, wanted).model_dump_json()

    def follow(self, scenario: str, household: int) -> str:
        """One household, quarter by quarter, with and without the changes."""
        read = Scenario.model_validate_json(scenario)
        params, seed = build_params(self.registry, read), read.uncertainty.seed
        return follow_household(self.snapshot, read, params, seed, household).model_dump_json()


def pack_part(runs: Ensemble) -> bytes:
    arrays = {f"effects/{name}": values for name, values in runs.effects.items()}
    arrays |= {f"changes/{name}": values for name, values in runs.changes.items()}
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, draws=runs.draws, **arrays)
    return buffer.getvalue()


def unpack_part(content: bytes, drivers: tuple[str, ...]) -> Ensemble:
    with np.load(io.BytesIO(content), allow_pickle=False) as stored:

        def group(prefix: str) -> dict[str, np.ndarray]:
            return {n.removeprefix(prefix): stored[n] for n in stored.files if n.startswith(prefix)}

        return Ensemble(drivers, stored["draws"], group("effects/"), group("changes/"))


def token(scenario: str) -> str:
    """The share link's code for a scenario."""
    return to_url_token(Scenario.model_validate_json(scenario))


def read_token(code: str) -> str:
    """The scenario in a share link, as JSON. Raises `ScenarioError` for anything else."""
    return from_url_token(code).model_dump_json()
