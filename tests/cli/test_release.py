"""A release is refused until everything in it is real and checked."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from ripple import release
from ripple.main import app
from ripple_engine.store import load_snapshot, pack
from ripple_engine.types import Registry, SnapshotVersions
from typer.testing import CliRunner

from pipeline.manifest import Manifest
from pipeline.registry import load_registry
from pipeline.release import BEHAVIOUR, SOURCES, TRIALS, save_base
from reality import EVENTS
from tests.pipeline.test_release import built, exposure, policies
from trials.package import Anchor, ReleaseError

VERSIONS = SnapshotVersions(data="2024.1", trials="1.0", behaviour="1.0")


@pytest.fixture(scope="module")
def pieces(tmp_path_factory: pytest.TempPathFactory) -> release.Parts:
    """Every piece of a release of the invented country, with nothing wrong."""
    folder = tmp_path_factory.mktemp("pieces")
    base = built(tmp_path_factory.mktemp("laws"))
    save_base(base, folder / "base")
    (folder / "exposure.npz").write_bytes(pack(exposure(base)))
    (folder / "policies.npz").write_bytes(pack(policies()))
    (folder / "report.json").write_text(json.dumps({"held_out_year": {"passed": True}}))
    names = {name for group in SOURCES.values() for name in group} - {TRIALS, BEHAVIOUR}
    (folder / "manifest.json").write_text(
        Manifest.model_validate(
            {
                "sources": [
                    {
                        "id": name, "title": name, "publisher": "Nobody", "source_type": "law",
                        "release": "1", "licence": "None", "retrieved": None, "files": [],
                    }
                    for name in sorted(names)
                ]
            }
        ).render()
    )  # fmt: skip
    (folder / "reality.json").write_text(
        json.dumps(
            [
                {
                    "id": name,
                    "name": name,
                    "passed": name != "tellers",
                    "explanation": "The data stop too early." if name == "tellers" else "",
                }
                for name in EVENTS
            ]
        )
    )
    registry = load_registry(release.REGISTRY).model_dump(mode="json")
    done = [entry | {"placeholder": False} for entry in registry]
    (folder / "registry.yaml").write_text(yaml.safe_dump(done))
    return release.Parts(
        base=folder / "base",
        exposure=folder / "exposure.npz",
        policies=folder / "policies.npz",
        behaviour_report=folder / "report.json",
        manifest=folder / "manifest.json",
        reality=folder / "reality.json",
        registry=folder / "registry.yaml",
    )


@pytest.fixture(autouse=True)
def anchors(monkeypatch: pytest.MonkeyPatch) -> None:
    planner = Anchor(occupation="11-1011", title="Chief", low=0.0, high=1.0, reason="Invented.")
    monkeypatch.setattr(release, "read_anchors", lambda: (planner,))


def test_a_complete_release_is_written(pieces: release.Parts, tmp_path: Path) -> None:
    assert release.problems(pieces) == []
    release.build(pieces, VERSIONS, tmp_path / "out")
    snapshot = load_snapshot(tmp_path / "out")
    assert not snapshot.meta.placeholder
    assert snapshot.meta.versions == VERSIONS
    titles = json.loads((tmp_path / "out" / "titles.json").read_text())
    assert next(iter(titles.values())) == ["Boss", "Head"]
    assert set(titles) <= {one.code for one in snapshot.meta.occupations}
    registry = Registry.model_validate_json((tmp_path / "out" / "registry.json").read_text())
    assert not any(entry.placeholder for entry in registry.root)


def test_todays_registry_isnt_ready() -> None:
    found = release.registry_problems(load_registry(release.REGISTRY))
    assert "prices.adjustment_speed is still a placeholder" in found


@pytest.mark.parametrize(
    ("piece", "content", "message"),
    [
        ("behaviour_report", {"held_out_year": {"passed": False}}, "misses the held-out year"),
        ("reality", [], "no reality check"),
        (
            "reality",
            [{"id": "two", "name": "two", "passed": False, "explanation": " "}],
            "two fails without",
        ),
        (
            "reality",
            [{"id": "two", "name": "two", "passed": True}],
            "tellers has not been compared",
        ),
    ],
)
def test_a_failed_check_stops_it(
    pieces: release.Parts, tmp_path: Path, piece: str, content: object, message: str
) -> None:
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(content))
    with pytest.raises(ReleaseError, match=message):
        release.build(replace(pieces, **{piece: changed}), VERSIONS, tmp_path / "out")  # type: ignore[arg-type]
    assert not (tmp_path / "out").exists()


def test_placeholders_stop_it(pieces: release.Parts, tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="gig_pay_ratio is still a placeholder"):
        release.build(replace(pieces, registry=release.REGISTRY), VERSIONS, tmp_path / "out")


def test_evidence_that_isnt_allowed_stops_it(pieces: release.Parts, tmp_path: Path) -> None:
    content = json.loads(pieces.manifest.read_text())
    content["sources"][0]["title"] = "A study of something"
    changed = tmp_path / "manifest.json"
    changed.write_text(json.dumps(content))
    found = release.manifest_problems(replace(pieces, manifest=changed))
    assert len(found) == 1
    assert "isn't evidence" in found[0]


def test_implausible_savings_stop_it(
    pieces: release.Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    never = Anchor(occupation="11-1011", title="Chief", low=0.99, high=1.0, reason="Invented.")
    monkeypatch.setattr(release, "read_anchors", lambda: (never,))
    assert "Chief" in release.anchor_problems(pieces)[0]


def test_everything_missing_is_listed_at_once(tmp_path: Path) -> None:
    nowhere = release.Parts(
        *(tmp_path / name for name in ("a", "b", "c", "d", "e", "f")), release.REGISTRY
    )
    found = release.problems(nowhere)
    assert sum(one.endswith("is missing") for one in found) == 6


def test_commands_leave_with_the_right_code(
    pieces: release.Parts, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ripple(*arguments: object) -> tuple[int, str]:
        shown = CliRunner().invoke(app, [str(one) for one in arguments])
        return shown.exit_code, shown.output

    versions = ("--data-version", "2024.1", "--trials-version", "1.0", "--behaviour-version", "1.0")
    monkeypatch.setattr(release, "Parts", lambda: pieces)
    for name in ("reality", "heldout", "anchors"):
        assert ripple("checks", name) == (0, f"{name}: passed\n")
    code, text = ripple("checks", "reality", "--json")
    assert (code, json.loads(text)["passed"]) == (0, True)
    assert ripple("release", "build", *versions, "--out", tmp_path / "out")[0] == 0
    assert ripple("release", "build", "--data-version", "2024.1")[0] == 2
    assert ripple("release", "build", *versions[:-1], "", "--out", tmp_path / "no")[0] == 2

    unready = replace(pieces, registry=release.REGISTRY)
    monkeypatch.setattr(release, "Parts", lambda: unready)
    code, text = ripple("release", "build", *versions, "--out", tmp_path / "no")
    assert code == 1
    assert "not ready for release" in text
    assert ripple("registry", "validate")[0] == 1


def test_data_steps_keep_their_own_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def note(arguments: list[str]) -> int:
        seen.append(arguments)
        return 1

    monkeypatch.setattr("pipeline.__main__.main", note)
    shown = CliRunner().invoke(app, ["data", "download", "--offline"])
    assert shown.exit_code == 1
    assert seen == [["download", "--offline"]]
