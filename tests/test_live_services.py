"""What the online services share with the engine and the trials."""

import copy
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from ripple import ROOT
from ripple.scenarios import PRESETS, read_scenario
from ripple_engine.evidence import appeals_to_evidence
from ripple_engine.scenario import Scenario, ScenarioError, check_scenario
from ripple_engine.store import load_snapshot
from ripple_engine.types import Snapshot

from tools.example import save_example
from trials.prices import price_on, read_prices

CASES = json.loads((ROOT / "tests" / "fixtures" / "scenarios.json").read_text())["cases"]
LIVE = yaml.safe_load((ROOT / "config" / "llm.yaml").read_text())["live"]


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Snapshot:
    folder: Path = tmp_path_factory.mktemp("example")
    save_example(folder, copies=1)
    return load_snapshot(folder)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_engine_and_the_services_accept_the_same_scenarios(
    case: dict[str, Any], snapshot: Snapshot
) -> None:
    start = read_scenario(PRESETS / "what_ai_can_do.yaml", snapshot.meta).model_dump(mode="json")
    content = copy.deepcopy(start)
    for path, value in case["change"].items():
        *parents, last = path.split(".")
        part = content
        for name in parents:
            part = part[name]
        part[last] = value
    if case["ok"]:
        check_scenario(Scenario.model_validate_json(json.dumps(content)), snapshot.meta)
    else:
        with pytest.raises((ValidationError, ScenarioError)):
            check_scenario(Scenario.model_validate_json(json.dumps(content)), snapshot.meta)


@pytest.mark.parametrize("name", LIVE["tasks"])
def test_every_live_task_has_a_price_and_rules_about_evidence(name: str) -> None:
    task = LIVE["tasks"][name]
    assert price_on(read_prices(), task["model"], date.max).output > 0
    prompt = (ROOT / "prompts" / task["prompt"]).read_text()
    assert "Don't cite or recall studies, surveys, reports, experts or statistics" in prompt
    # The rule itself names what is ruled out.
    assert not appeals_to_evidence(
        prompt.replace("studies, surveys, reports, experts or statistics", "")
    )
