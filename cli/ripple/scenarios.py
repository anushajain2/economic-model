"""Read scenario files. A file may leave out its versions, which then are those of the data."""

from pathlib import Path
from typing import Any

import yaml
from ripple_engine.conventions import ENGINE_VERSION
from ripple_engine.scenario import Scenario, ScenarioError, check_scenario
from ripple_engine.types import Meta, Record

from ripple import ROOT

PRESETS = ROOT / "scenarios"


class Preset(Record):
    """One line of the preset list. look_at: the headlines it is about, by name."""

    name: str
    question: str
    look_at: tuple[str, ...]


def read_scenario(path: Path, meta: Meta) -> Scenario:
    """Raises `ScenarioError` or a validation error if the file can't be run on this data."""
    content: Any = yaml.safe_load(path.read_text())
    if not isinstance(content, dict):
        raise ScenarioError(f"{path} doesn't describe a scenario")
    versions = meta.versions.model_dump() | {"engine": ENGINE_VERSION}
    scenario = Scenario.model_validate({"version": versions} | content)
    check_scenario(scenario, meta)
    return scenario


def read_presets(folder: Path = PRESETS) -> list[Preset]:
    """The presets in the order they are shown."""
    return [
        Preset.model_validate(one) for one in yaml.safe_load((folder / "index.yaml").read_text())
    ]
