"""The `ripple` command on a made-up economy."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from ripple import ROOT
from ripple.main import app, headlines
from ripple.runs import run_scenario
from ripple.scenarios import PRESETS, read_presets, read_scenario
from ripple_engine.conventions import Status
from ripple_engine.scenario import scenario_hash
from ripple_engine.store import load_snapshot
from typer.testing import CliRunner, Result

from pipeline.registry import load_registry
from tools.example import save_example

GOLDEN = ROOT / "tests" / "golden" / "what_ai_can_do.json"
RUNS = 40


def ripple(*arguments: object) -> Result:
    return CliRunner().invoke(app, [str(one) for one in arguments])


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("example")
    save_example(folder, copies=5)
    return folder


@pytest.fixture(scope="module")
def short(data: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The first preset over one year."""
    content = yaml.safe_load((PRESETS / "what_ai_can_do.yaml").read_text())
    path = tmp_path_factory.mktemp("scenario") / "short.yaml"
    path.write_text(yaml.safe_dump(content | {"horizon_quarters": 4}))
    return path


def test_a_run_matches_the_result_kept_on_file(data: Path) -> None:
    """Within 1% for central values and 5% of the range's width for its ends. A change must come
    with an explanation: remake the file with `python -m tests.cli.test_run`."""
    kept, found = json.loads(GOLDEN.read_text()), golden(data)
    assert found.keys() == kept.keys()
    for name, tile in kept.items():
        width = tile["high"] - tile["low"]
        assert found[name]["central"] == pytest.approx(tile["central"], rel=0.01, abs=1e-12), name
        for end in ("low", "high"):
            assert found[name][end] == pytest.approx(tile[end], abs=0.05 * width + 1e-12), name


def golden(data: Path) -> dict[str, dict[str, float]]:
    """The headlines of the first preset on the example economy."""
    snapshot = load_snapshot(data)
    scenario = read_scenario(PRESETS / "what_ai_can_do.yaml", snapshot.meta)
    scenario = scenario.model_copy(
        update={"uncertainty": scenario.uncertainty.model_copy(update={"runs": RUNS})}
    )
    registry = load_registry(ROOT / "params" / "registry.yaml")
    description, _ = run_scenario(snapshot, registry, scenario, processes=1)
    return {
        tile["name"]: {name: tile[name] for name in ("central", "low", "high")}
        for tile in description["tiles"]
    }


def test_a_run_writes_its_files_and_prints_headlines(
    data: Path, short: Path, tmp_path: Path
) -> None:
    shown = ripple("run", short, "--runs", 3, "--data", data, "--out", tmp_path, "--processes", 1)
    assert shown.exit_code == 0, shown.output
    lines = shown.output.splitlines()
    assert lines[0] == "AI does what it already can"
    assert lines[1].startswith("MADE-UP NUMBERS")
    assert len(lines) == 8
    assert all("(likely " in line for line in lines[2:])
    assert "%" in lines[4]
    assert "{" not in shown.output
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["runs"] == 3
    with np.load(tmp_path / "values.npz", allow_pickle=False) as values:
        assert values["scenario/employment.total"].shape == (4,)


def test_options_change_the_run(data: Path, short: Path) -> None:
    def run(*more: object) -> dict[str, Any]:
        shown = ripple("run", short, "--runs", 1, "--data", data, "--json", "--processes", 1, *more)
        assert shown.exit_code == 0, shown.output
        found: dict[str, Any] = json.loads(shown.output)
        return found

    plain, other = run(), run("--seed", 7)
    assert plain["seed"] == 42
    assert other["seed"] == 7
    assert plain["hash"] != other["hash"]
    assert plain["tiles"] == run("--subsample")["tiles"]  # already small enough


def test_processes_share_the_work_without_changing_it(data: Path, short: Path) -> None:
    one, two = (
        ripple("run", short, "--runs", 6, "--data", data, "--json", "--processes", count)
        for count in (1, 2)
    )
    assert one.exit_code == two.exit_code == 0
    assert json.loads(one.output) == json.loads(two.output)


def test_input_that_cant_be_used_says_why(data: Path, short: Path, tmp_path: Path) -> None:
    nothing = ripple("run", short, "--data", tmp_path)
    assert nothing.exit_code == 2
    assert "ripple example" in nothing.output
    bad = tmp_path / "bad.yaml"
    for text, message in (
        ("[]", "doesn't describe a scenario"),
        ("label: [", "can't be run"),
        (short.read_text().replace("spread: 1.0", "spread: 3.0"), "less than or equal to 1"),
    ):
        bad.write_text(text)
        shown = ripple("run", bad, "--data", data)
        assert shown.exit_code == 2, text
        assert message in shown.output
    missing = ripple("run", PRESETS / "coders_and_ai.yaml", "--data", data)
    assert missing.exit_code == 2
    assert "15-1251" in missing.output
    (tmp_path / "meta.json").write_text("{}")
    assert ripple("run", short, "--data", tmp_path).exit_code == 2


def test_every_preset_is_listed_and_written_for_the_real_lists(data: Path) -> None:
    listed = read_presets()
    files = {path.stem for path in PRESETS.glob("*.yaml")} - {"index"}
    assert {one.name for one in listed} == files
    meta = load_snapshot(data).meta
    settings = set()
    for one in listed:
        content = yaml.safe_load((PRESETS / f"{one.name}.yaml").read_text())
        assert content["scenario"] == one.name
        assert one.question.endswith("?")
        if content["ai"].get("overrides"):
            continue
        settings.add(scenario_hash(read_scenario(PRESETS / f"{one.name}.yaml", meta)))
    assert len(settings) == 6


def test_presets_are_built_with_everything_the_website_shows(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "scenarios"
    folder.mkdir()
    (folder / "index.yaml").write_text(
        "\n".join(
            f"- {{name: {name}, question: 'Why?', look_at: [jobs]}}"
            for name in ("ai_dividend", "coders_and_ai")
        )
    )
    for name in ("ai_dividend", "coders_and_ai"):
        content = yaml.safe_load((PRESETS / f"{name}.yaml").read_text()) | {"horizon_quarters": 3}
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(content))
    monkeypatch.setattr("ripple.main.PRESETS", folder)
    monkeypatch.setattr("ripple.main.read_presets", lambda: read_presets(folder))
    out = tmp_path / "out"
    shown = ripple("presets", "build", "--runs", 20, "--data", data, "--out", out, "--processes", 1)
    assert shown.exit_code == 0, shown.output
    assert "left out coders_and_ai: no occupation has the code 15-1251" in shown.output
    assert [one["name"] for one in json.loads((out / "index.json").read_text())] == ["ai_dividend"]
    saved = json.loads((out / "ai_dividend" / "result.json").read_text())
    assert set(saved["noise"]) == set(saved["causes"]) == {one["name"] for one in saved["tiles"]}
    assert len(saved["drivers"]["jobs"]["top"]) == 5


def test_real_data_must_have_every_code_a_preset_names(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = load_snapshot(data)
    arrays = {
        name: entry.model_copy(update={"placeholder": False})
        for name, entry in snapshot.meta.arrays.items()
    }
    real = snapshot.meta.model_copy(update={"placeholder": False, "arrays": arrays})
    monkeypatch.setattr("ripple.main.load_snapshot", lambda _: replace(snapshot, meta=real))
    about_coders = [one for one in read_presets() if one.name == "coders_and_ai"]
    monkeypatch.setattr("ripple.main.read_presets", lambda: about_coders)
    shown = ripple("presets", "build", "--data", data, "--out", tmp_path)
    assert shown.exit_code == 2
    assert "coders_and_ai can't be run" in shown.output


def test_a_central_value_outside_its_range_is_pointed_out(data: Path, short: Path) -> None:
    shown = ripple("run", short, "--runs", 2, "--data", data, "--json", "--processes", 1)
    description = json.loads(shown.output)
    registry = load_registry(ROOT / "params" / "registry.yaml")
    first = description["tiles"][0]
    for outside in (False, True):
        first["outside"] = outside
        line = headlines(description, registry).splitlines()[2]
        assert line.endswith("outside its own likely range") == outside


def test_the_example_is_marked_as_made_up(tmp_path: Path) -> None:
    assert ripple("example", "--out", tmp_path, "--copies", 1).exit_code == 0
    snapshot = load_snapshot(tmp_path)
    assert snapshot.meta.placeholder
    assert "made up" in snapshot.meta.occupations[0].label
    assert (snapshot.households.p_status == Status.EMPLOYED).any()


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as place:
        save_example(Path(place), copies=5)
        GOLDEN.write_text(json.dumps(golden(Path(place)), indent=1) + "\n")
