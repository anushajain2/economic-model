"""The files the website loads."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ripple import ROOT
from ripple.runs import run_scenario, write
from ripple.scenarios import PRESETS, read_scenario
from ripple_engine.conventions import ChildAge, HouseholdKind, TypeKey
from ripple_engine.scenario import from_url_token, scenario_hash
from ripple_engine.similar import Profile, details
from ripple_engine.store import load_snapshot
from ripple_engine.types import Snapshot

from pipeline.registry import load_registry
from tools import web_data
from tools.example import save_example
from tools.web_parity import differences

NAME = "what_ai_can_do"
CLERK = "Clerks"


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("example")
    save_example(folder, copies=2)
    (folder / "titles.json").write_text(json.dumps({CLERK: ["Filing clerk"]}))
    return folder


@pytest.fixture(scope="module")
def snapshot(data: Path) -> Snapshot:
    return load_snapshot(data)


@pytest.fixture(scope="module")
def site(data: Path, snapshot: Snapshot, tmp_path_factory: pytest.TempPathFactory) -> Path:
    presets = tmp_path_factory.mktemp("presets")
    scenario = read_scenario(PRESETS / f"{NAME}.yaml", snapshot.meta)
    short = scenario.uncertainty.model_copy(update={"runs": 2})
    registry = load_registry(ROOT / "params" / "registry.yaml")
    found = run_scenario(
        snapshot, registry, scenario.model_copy(update={"uncertainty": short}), processes=1
    )
    write(presets / NAME, *found)
    out = tmp_path_factory.mktemp("site") / "data"
    web_data.write(data, presets, out)
    return out


def read(site: Path, name: str) -> Any:  # noqa: ANN401 - JSON
    return json.loads((site / f"{name}.json").read_text())


def test_only_presets_with_results_are_listed_and_their_links_work(
    site: Path, snapshot: Snapshot
) -> None:
    (one,) = read(site, "site")["presets"]
    wanted = read_scenario(PRESETS / f"{NAME}.yaml", snapshot.meta)
    assert scenario_hash(from_url_token(one["token"])) == scenario_hash(wanted)
    assert one["scenario"] == wanted.model_dump(mode="json")


def test_every_listed_file_is_there(site: Path) -> None:
    content = read(site, "site")
    assert (site / "engine" / content["wheel"]).is_file()
    assert {one.name for one in (site / "snapshot").iterdir()} == set(content["snapshot"])
    assert content["placeholder"] is True


def test_the_build_changes_with_the_data(site: Path, data: Path, tmp_path: Path) -> None:
    web_data.write(data, site / "presets", tmp_path / "same")
    assert read(tmp_path / "same", "site")["build"] == read(site, "site")["build"]
    changed = tmp_path / "presets"
    (changed / NAME).mkdir(parents=True)
    for path in (site / "presets" / NAME).iterdir():
        (changed / NAME / path.name).write_bytes(path.read_bytes())
    result = json.loads((changed / NAME / "result.json").read_text())
    result["tiles"][0]["central"] += 1
    (changed / NAME / "result.json").write_text(json.dumps(result))
    web_data.write(data, changed, tmp_path / "other")
    assert read(tmp_path / "other", "site")["build"] != read(site, "site")["build"]


def test_every_source_of_a_number_is_described(site: Path) -> None:
    content, graph = read(site, "site"), read(site, "graph")
    for node in graph["nodes"]:
        if node["id"].startswith("data."):
            entry = content["arrays"][node["id"].removeprefix("data.")]
            assert set(entry["sources"]) <= {one["id"] for one in content["sources"]}
        if node["id"].startswith("parameter."):
            name = node["id"].removeprefix("parameter.")
            assert name in {one["id"] for one in content["registry"]}


def test_every_argument_a_parameter_rests_on_is_there(site: Path) -> None:
    notes = read(site, "reasoning")
    for one in read(site, "site")["registry"]:
        if one["basis"] == "reasoning":
            assert len(notes[one["reference"]]) > 0


def test_jobs_add_up(site: Path, snapshot: Snapshot) -> None:
    jobs = read(site, "jobs")
    assert [one["code"] for one in jobs] == [one.code for one in snapshot.meta.occupations]
    assert [one["titles"] for one in jobs if one["code"] == CLERK] == [["Filing clerk"]]
    assert "titles.json" not in read(site, "site")["snapshot"]
    assert sum(one["jobs"] for one in jobs) == pytest.approx(snapshot.labour.emp.sum())
    for place, one in enumerate(jobs):
        low, middle, high = one["saving"]
        assert low <= middle <= high
        # The example has few enough tasks for all of them to be listed.
        tasks = one["helped"] + one["untouched"]
        assert sum(task["share"] for task in tasks) == pytest.approx(1)
        total = sum(task["share"] * task["saving"] for task in tasks)
        assert total == pytest.approx(snapshot.exposure.H[place, 1])
        assert {task["label"] for task in one["helped"]}.isdisjoint(
            task["label"] for task in one["untouched"]
        )
        assert one["code"] not in {move["to"] for move in one["moves"]}
        pay = (snapshot.labour.emp * snapshot.labour.wage).sum(axis=0) / snapshot.labour.emp.sum(0)
        for move in one["moves"]:
            to = [other["code"] for other in jobs].index(move["to"])
            assert move["pay"] == pytest.approx(pay[to] / pay[place] - 1)


def test_choices_for_a_household_match_the_engines_codes(snapshot: Snapshot) -> None:
    known = details(snapshot)
    assert set(web_data.PROFILE) <= set(Profile.model_fields)
    for name, choices in web_data.PROFILE.items():
        assert known[name].min() >= 0, name
        assert known[name].max() < len(choices), name
    assert len(web_data.PROFILE["kind"]) == len(HouseholdKind)
    assert len(web_data.PROFILE["youngest_child"]) == 1 + len(ChildAge)
    assert {"KIND", "YOUNGEST_CHILD", "TENURE", "AREA", "INCOME_FIFTH"} <= {
        one.name for one in TypeKey
    }


def test_nothing_private_or_secret_is_published(site: Path) -> None:
    text = "".join(path.read_text() for path in site.glob("*.json"))
    assert not re.search(r"/Users/|/home/|sk-ant-|@[a-z]+\.(com|org)", text)


def test_differences_between_two_sides_are_found() -> None:
    one = {"a": np.array([1.0, 100.0]), "b": np.array([0.0])}
    other = {"a": np.array([1.0, 101.0]), "b": np.array([0.0])}
    assert differences(one, other) == {"a": pytest.approx(0.01), "b": 0.0}
    with pytest.raises(ValueError, match="different results"):
        differences(one, {"a": one["a"]})
