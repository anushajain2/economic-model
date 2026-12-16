"""Compare the model with past events: `python -m reality <step>`.

`run` writes the report that the website shows. `speed` measures how fast prices adjust from an
earlier petrol rise, for a person to enter in the parameter registry.
"""

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import yaml
from ripple_engine.store import unpack
from ripple_engine.types import ExposureArrays, PolicyArrays, Registry, Snapshot, SnapshotVersions

from behaviour.__main__ import EXPOSURE, RESULTS
from behaviour.__main__ import _sources as sources
from pipeline.__main__ import BASE, RAW, ROOT, TIDY
from pipeline.download import saved_files
from pipeline.parse import load
from pipeline.registry import load_registry
from pipeline.release import assemble, load_base
from reality.events import FROM_TABLES, Outcome, Tables, payments, price_speed
from reality.measured import MissingDataError, read_payments

POLICIES = RESULTS / "policies.npz"
REPORT = ROOT / "reports" / "reality_checks.json"
EXPLANATIONS = Path(__file__).parent / "explanations.yaml"
PAYMENT_FILES = "bls_ce_payments"
SPEED = "prices.adjustment_speed"


def say(text: str) -> None:
    sys.stdout.write(text + "\n")


def missing_pieces() -> list[Path]:
    """What has to be built before anything can be compared."""
    return [path for path in (BASE, EXPOSURE, POLICIES) if not path.exists()]


def _snapshot() -> Snapshot:
    versions = SnapshotVersions(data="2000.1", trials="0.0", behaviour="0.0")  # never published
    return assemble(
        load_base(BASE),
        unpack(ExposureArrays, EXPOSURE.read_bytes()),
        unpack(PolicyArrays, POLICIES.read_bytes()),
        versions,
        sources(),
    )


def _registry() -> Registry:
    return load_registry(ROOT / "params" / "registry.yaml")


def compare(
    snapshot: Snapshot, tables: Tables, params: Mapping[str, float], payment_files: Path
) -> tuple[dict[str, Outcome], dict[str, str]]:
    """What each comparison found, and why any couldn't be made, by event."""

    def from_survey() -> Outcome:
        if not payment_files.is_dir():
            raise MissingDataError("the 2020 household survey isn't downloaded")
        return payments(snapshot, read_payments(payment_files))

    jobs: dict[str, Callable[[], Outcome]] = {"payments": from_survey}
    jobs |= {name: partial(event, snapshot, tables, params) for name, event in FROM_TABLES.items()}
    found, missing = {}, {}
    for name, job in jobs.items():
        try:
            found[name] = job()
        except MissingDataError as error:
            missing[name] = str(error)
    return found, missing


def report(found: Mapping[str, Outcome], explanations: Mapping[str, str]) -> list[dict[str, Any]]:
    """The report's entries. A failure keeps its place, with a person's explanation if any."""
    return [
        {"id": name} | asdict(one) | {"explanation": explanations.get(name, "").strip()}
        for name, one in found.items()
    ]


def run() -> int:
    params = {one.id: one.value for one in _registry().root}
    found, missing = compare(_snapshot(), load(TIDY), params, saved_files(PAYMENT_FILES, RAW))
    explanations = yaml.safe_load(EXPLANATIONS.read_text()) or {}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report(found, explanations), indent=1) + "\n")
    for one in found.values():
        say(f"{'passed' if one.passed else 'failed':8} {one.name}")
    for name, why in missing.items():
        say(f"not run  {name}: {why}")
    return len(missing) + sum(not one.passed for one in found.values())


def speed() -> int:
    entry = next(one for one in _registry().root if one.id == SPEED)
    if entry.range is None:
        raise ValueError(f"{SPEED} has no range to search")
    try:
        found = price_speed(_snapshot(), load(TIDY), *entry.range)
    except MissingDataError as error:
        say(f"not measured: {error}")
        return 1
    say(f"prices close {found:.2f} of the gap each quarter. The registry has {entry.value}.")
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reality", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("run", help="compare the model with five past events")
    steps.add_parser("speed", help="measure how fast prices adjust")
    step = {"run": run, "speed": speed}[parser.parse_args(arguments).step]
    if pieces := missing_pieces():
        for path in pieces:
            say(f"missing  {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        return 1
    return int(step() > 0)


if __name__ == "__main__":
    sys.exit(main())
