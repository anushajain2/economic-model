"""The commands, from saved files to the report."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from ripple_engine.types import Snapshot

from reality import EVENTS, events
from reality import __main__ as steps
from tests.reality.test_events import PARAMS, petrol_tables, series, snapshot

__all__ = ["snapshot"]  # a fixture


@pytest.fixture
def tables(snapshot: Snapshot) -> dict[str, pd.DataFrame]:
    made = petrol_tables(snapshot, scale=-1.0, speed=0.4)
    washing = series("CUUR0000SS30021", {(2017, 4): 100.0, (2018, 3): 102.0})
    made["consumer_prices"] = pd.concat([made["consumer_prices"], pd.DataFrame(washing)])
    return made


def test_what_can_be_compared_is_and_the_rest_is_named(
    snapshot: Snapshot, tables: dict[str, pd.DataFrame], tmp_path: Path
) -> None:
    found, missing = steps.compare(snapshot, tables, PARAMS, tmp_path / "none")
    assert set(found) | set(missing) == set(EVENTS)
    assert set(found) == {"petrol", "washing_machines"}
    assert "isn't downloaded" in missing["payments"]
    assert [one.name for one in found.values()] == [EVENTS[name] for name in found]


def test_a_failure_stays_in_the_report(
    snapshot: Snapshot, tables: dict[str, pd.DataFrame], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    (tmp_path / "why.yaml").write_text("petrol: Refiners had a fire.\n")
    monkeypatch.setattr(steps, "_snapshot", lambda: snapshot)
    monkeypatch.setattr(steps, "missing_pieces", list)
    monkeypatch.setattr(steps, "load", lambda _: tables)
    monkeypatch.setattr(steps, "RAW", tmp_path)
    monkeypatch.setattr(steps, "REPORT", tmp_path / "reports" / "report.json")
    monkeypatch.setattr(steps, "EXPLANATIONS", tmp_path / "why.yaml")
    assert steps.main(["run"]) == 1
    written = {one["id"]: one for one in json.loads(steps.REPORT.read_text())}
    assert not written["petrol"]["passed"]
    assert written["petrol"]["explanation"] == "Refiners had a fire."
    assert written["washing_machines"]["passed"]
    assert written["washing_machines"]["rows"][0]["low"] is None
    said = capsys.readouterr().out
    assert "failed   The rise in petrol prices" in said
    assert "not run  lockdown" in said

    right = petrol_tables(snapshot, speed=0.4)
    monkeypatch.setattr(steps, "load", lambda _: right)
    assert steps.main(["speed"]) == 0
    assert "close 0.40 of the gap" in capsys.readouterr().out
    monkeypatch.setattr(steps, "load", lambda _: {})
    assert steps.main(["speed"]) == 1


def test_without_data_it_says_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("BASE", "EXPOSURE", "POLICIES"):
        monkeypatch.setattr(steps, name, tmp_path / name.lower())
    (tmp_path / "base").mkdir()
    for step in ("run", "speed"):
        assert steps.main([step]) == 1
        said = capsys.readouterr().out
        assert "missing" in said
        assert "exposure" in said
        assert "base" not in said


def test_the_written_explanations_belong_to_events() -> None:
    assert set(yaml.safe_load(steps.EXPLANATIONS.read_text()) or {}) <= set(EVENTS)
    assert set(events.FROM_TABLES) | {"payments"} == set(EVENTS)
