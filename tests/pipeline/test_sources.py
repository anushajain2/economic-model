import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from ripple_engine.conventions import SourceType

from pipeline import __main__ as cli
from pipeline import download as d
from pipeline.manifest import (
    EvidenceRuleError,
    Manifest,
    build_manifest,
    check_evidence_rule,
)
from pipeline.sources import Source, SourceError, get_source, load_sources

ROOT = Path(__file__).resolve().parents[2]
TODAY = date(2026, 1, 2)
TABLE = SourceType.STATISTICAL_TABLE


def made_up(**changes: object) -> Source:
    given = {
        "id": "made_up",
        "title": "Made-up table",
        "publisher": "Nobody",
        "source_type": TABLE,
        "urls": ("https://example.test/a/one.csv", "https://example.test/a/two.csv"),
        "release": "2024",
    }
    return Source(**(given | changes))  # type: ignore[arg-type]


def serving(replies: dict[str, list[httpx.Response]]) -> httpx.Client:
    """A stand-in for the internet: each address gives its replies in turn."""
    return httpx.Client(
        transport=httpx.MockTransport(lambda request: replies[str(request.url)].pop(0))
    )


def csv(text: str) -> httpx.Response:
    return httpx.Response(200, text=text, headers={"content-type": "text/csv"})


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    source = made_up()
    client = serving({url: [csv(url)] for url in source.urls})
    d.download(source, tmp_path, client=client, today=TODAY)
    return tmp_path


# --- declarations ---


def test_every_source_loads_and_points_at_files() -> None:
    sources = load_sources()
    assert len(sources) == 30
    for source in sources:
        kept_here = source.source_type in (SourceType.LAW, SourceType.PRICE_LIST)
        assert bool(source.urls) != kept_here, source.id
    assert get_source("bls_nem").drop_columns


def test_unknown_source() -> None:
    with pytest.raises(SourceError, match="no source called"):
        get_source("think_tank")


@pytest.mark.parametrize(
    "wrong",
    [
        {"source_type": "report"},
        {"id": "Made Up"},
        {"release": " "},
        {"urls": ("http://example.test/one.csv",)},
        {"urls": ("https://example.test/one.csv", "https://example.test/b/one.csv")},
    ],
)
def test_bad_declarations_fail_to_load(wrong: dict[str, object]) -> None:
    with pytest.raises(SourceError):
        made_up(**wrong)


# --- downloads ---


def test_download_saves_each_file_once(cache: Path) -> None:
    files = d.download(made_up(), cache, client=serving({}))  # any request would fail
    assert [file.name for file in files] == ["one.csv", "two.csv"]
    assert files[0].read_text() == "https://example.test/a/one.csv"
    assert json.loads((files[0].parent / "retrieved.json").read_text()) == {
        "retrieved": "2026-01-02"
    }


def test_download_tries_three_times_with_longer_pauses(tmp_path: Path) -> None:
    source, pauses = made_up(urls=("https://example.test/one.csv",)), list[float]()
    busy = httpx.Response(503)
    client = serving({source.urls[0]: [busy, busy, csv("ok")]})
    (file,) = d.download(source, tmp_path, client=client, wait=pauses.append)
    assert file.read_text() == "ok"
    assert pauses == [2.0, 4.0]
    client = serving({source.urls[0]: [busy] * 3})
    with pytest.raises(d.DownloadError, match="failed 3 times"):
        d.download(source, tmp_path / "b", client=client, wait=pauses.append)
    assert not list((tmp_path / "b").rglob("*.csv*"))


def test_a_web_page_is_not_a_data_file(tmp_path: Path) -> None:
    """Some publishers answer a wrong address with a normal page instead of an error."""
    source = made_up(urls=("https://example.test/one.csv",))
    page = httpx.Response(200, text="<html>", headers={"content-type": "text/html"})
    with pytest.raises(d.DownloadError, match="web page"):
        d.download(source, tmp_path, client=serving({source.urls[0]: [page]}))


def test_offline_never_opens_a_connection(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*_: object, **__: object) -> None:
        raise AssertionError("opened a connection")

    monkeypatch.setattr(httpx, "Client", no_network)
    monkeypatch.setattr("socket.socket.connect", no_network)
    assert len(d.download(made_up(), cache, offline=True)) == 2
    with pytest.raises(d.DownloadError, match=r"aren't in the cache(.|\n)*three.csv"):
        d.download(made_up(urls=("https://example.test/three.csv",)), cache, offline=True)


def test_files_saved_by_hand(tmp_path: Path) -> None:
    source = made_up(by_hand=True, urls=("https://example.test/one.csv",))
    with pytest.raises(d.DownloadError, match="must be saved by hand"):
        d.download(source, tmp_path, client=serving({}))
    folder = d.folder_of(source, tmp_path)
    folder.mkdir(parents=True)
    (folder / "one.csv").write_text("x")
    assert d.download(source, tmp_path, client=serving({})) == [folder / "one.csv"]


# --- checksums ---


def test_a_changed_file_is_caught(cache: Path) -> None:
    source, record = made_up(), cache / "checksums.yaml"
    files = d.download(source, cache, offline=True)
    with pytest.raises(d.ChecksumError, match="no recorded checksum"):
        d.verify(source, files, d.recorded_checksums(record))
    assert d.record_checksums(source, files, record) == ["one.csv", "two.csv"]
    d.verify(source, files, d.recorded_checksums(record))
    newer = made_up(urls=(*source.urls, "https://example.test/a/three.csv"))
    (files[0].parent / "three.csv").write_text("three")
    assert d.record_checksums(newer, d.download(newer, cache, offline=True), record) == [
        "three.csv"
    ]
    d.verify(source, files, d.recorded_checksums(record))  # the first two are still there
    files[1].write_text("tampered")
    assert d.record_checksums(source, files, record) == []  # never overwrites
    with pytest.raises(d.ChecksumError, match=r"two\.csv has changed"):
        d.verify(source, files, d.recorded_checksums(record))
    with pytest.raises(SourceError, match="expected files"):
        d.verify(source, files[:1], d.recorded_checksums(record))


# --- manifest ---


def manifest(cache: Path, **changes: object) -> Manifest:
    source = made_up(**changes)
    return build_manifest([source], {source.id: d.download(made_up(), cache, offline=True)})


def test_manifest_is_the_same_every_time(cache: Path) -> None:
    text = manifest(cache).render()
    assert text == manifest(cache).render()
    (entry,) = json.loads(text)["sources"]
    assert entry["retrieved"] == "2026-01-02"
    assert [file["name"] for file in entry["files"]] == ["one.csv", "two.csv"]
    assert len(entry["files"][0]["sha256"]) == 64
    assert [file["url"] for file in entry["files"]] == list(made_up().urls)
    both = [made_up(id="b"), made_up(id="a")]
    assert [one.id for one in build_manifest(both, {}).sources] == ["a", "b"]


@pytest.mark.parametrize(
    "title", ["Employment projections", "AI exposure score by job", "Report on the future of work"]
)
def test_predictions_and_reports_are_not_evidence(cache: Path, title: str) -> None:
    with pytest.raises(EvidenceRuleError, match="isn't evidence"):
        check_evidence_rule(manifest(cache, title=title))
    check_evidence_rule(manifest(cache))


def test_laws_need_citations(tmp_path: Path) -> None:
    source = made_up(source_type=SourceType.LAW, urls=())
    good, bad = tmp_path / "39.yaml", tmp_path / "06.yaml"
    good.write_text("citation: section 1\neffective: 2024-01-01\n")
    bad.write_text("citation:\neffective: 2024-01-01\n")
    check_evidence_rule(build_manifest([source], {source.id: [good]}))
    with pytest.raises(EvidenceRuleError, match=r"06\.yaml"):
        check_evidence_rule(build_manifest([source], {source.id: [good, bad]}))


def test_the_declared_sources_follow_the_evidence_rule() -> None:
    files = {s.id: cli.kept_files(s) for s in load_sources() if not s.urls}
    assert all(files.values())
    check_evidence_rule(build_manifest(load_sources(), files))


# --- the command ---


def test_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: Path) -> None:
    monkeypatch.setattr(cli, "RAW", cache)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(d, "CHECKSUMS_FILE", tmp_path / "checksums.yaml")
    monkeypatch.setattr(d.record_checksums, "__defaults__", (tmp_path / "checksums.yaml",))
    monkeypatch.setattr(d.recorded_checksums, "__defaults__", (tmp_path / "checksums.yaml",))
    said = list[str]()
    monkeypatch.setattr(cli, "say", said.append)
    monkeypatch.setattr(cli, "load_sources", lambda: (made_up(),))
    assert cli.main(["download", "--offline"]) == 0
    assert (tmp_path / "manifest.json").is_file()
    assert sum(line.startswith("review") for line in said) == 2
    monkeypatch.setattr(cli, "load_sources", lambda: (made_up(release="2025"),))
    assert cli.main(["download", "--offline"]) == 1
    assert said[-1].startswith("missing")


def test_law_command_lists_what_is_left(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    said = list[str]()
    monkeypatch.setattr(cli, "RULES", tmp_path)  # nothing filled in yet
    monkeypatch.setattr(cli, "say", said.append)
    assert cli.main(["laws"]) == 1
    assert "rules/ui/39.yaml" in said
    assert said[-1] == f"{3 * 51 + 2} law files still to fill in"
