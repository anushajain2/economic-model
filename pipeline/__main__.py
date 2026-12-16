"""Build the data: `python -m pipeline <step>`."""

import argparse
import sys
from pathlib import Path

from pandera.errors import SchemaError
from ripple_engine.conventions import Level, SourceType

from pipeline.build import build_base
from pipeline.download import DownloadError, download, record_checksums, saved_files, verify
from pipeline.laws import FAMILIES, read_laws, unfinished
from pipeline.manifest import build_manifest, check_evidence_rule
from pipeline.parse import load, parse_source, parsers, save
from pipeline.registry import load_registry, values_at
from pipeline.release import save_base
from pipeline.sources import Source, load_sources
from pipeline.states import STATES

ROOT = Path(__file__).resolve().parents[1]
DATA, RULES = ROOT / "data", ROOT / "rules"
RAW, MANIFEST = DATA / "raw", DATA / "manifest.json"
TIDY, BASE, REPORTS = (DATA / "interim" / name for name in ("tidy", "base", "reports"))
SEED = 1  # of the household sample: any fixed number does


def say(text: str) -> None:
    sys.stdout.write(text + "\n")


def kept_files(source: Source) -> list[Path]:
    """Files kept in the repository: laws and price lists."""
    if source.source_type is SourceType.PRICE_LIST:
        return [ROOT / "prices" / f"{source.id}.yaml"]
    patterns = [place.format(state="*") for place, name in FAMILIES.values() if name == source.id]
    return sorted(path for pattern in patterns for path in RULES.glob(pattern))


def download_all(offline: bool) -> int:
    """Fetch everything, check it and write the manifest. Returns how many sources failed."""
    files, failed = {}, 0
    for source in load_sources():
        if not source.urls:
            files[source.id] = kept_files(source)
            continue
        try:
            found = download(source, RAW, offline)
        except DownloadError as error:
            say(f"missing  {error}")
            failed += 1
            continue
        for name in record_checksums(source, found):
            say(f"review   {source.id}: {name} is new, and its checksum is now recorded")
        verify(source, found)
        files[source.id] = found
        say(f"ready    {source.id}")
    if not failed:
        manifest = build_manifest(load_sources(), files)
        check_evidence_rule(manifest)
        MANIFEST.write_text(manifest.render())
        say(f"wrote    {MANIFEST.relative_to(ROOT)}")
    return failed


def list_laws() -> int:
    """Law files still to be written or completed."""
    todo = unfinished(read_laws(RULES), [state.code for state in STATES])
    for place in todo:
        say(f"rules/{place}")
    say(f"{len(todo)} law files still to fill in")
    return len(todo)


def parse_all() -> int:
    """Tidy every downloaded source. Returns how many are missing or can't be read."""
    left = 0
    for source in parsers():
        folder = saved_files(source, RAW)
        if not folder.is_dir():
            say(f"missing  {source} isn't downloaded")
            left += 1
            continue
        try:
            tables = parse_source(source, folder)
        except (ValueError, SchemaError) as error:
            say(f"problem  {source}: {error}")
            left += 1
            continue
        save(tables, TIDY)
        say(f"tidied   {source}")
    return left


def build() -> int:
    """Build the base year. Returns how many law files still stand in the way."""
    states = [state.code for state in STATES]
    laws = read_laws(RULES)
    if todo := unfinished(laws, states):
        say(f"{len(todo)} law files still to fill in: see python -m pipeline laws")
        return len(todo)
    registry = load_registry(ROOT / "params" / "registry.yaml")
    low, values, high = (values_at(registry, level) for level in Level)
    base = build_base(load(TIDY), laws, states, values, SEED, reports=REPORTS, low=low, high=high)
    save_base(base, BASE)
    say(f"wrote    {BASE.relative_to(ROOT)}")
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    fetch = steps.add_parser("download", help="fetch and check every source")
    fetch.add_argument("--offline", action="store_true", help="only use files already saved")
    steps.add_parser("laws", help="list the law files still to fill in")
    steps.add_parser("parse", help="turn downloaded files into tidy tables")
    steps.add_parser("build", help="build the base year from the tidy tables and the laws")
    chosen = parser.parse_args(arguments)
    if chosen.step == "download":
        left = download_all(chosen.offline)
    else:
        left = {"laws": list_laws, "parse": parse_all, "build": build}[chosen.step]()
    return int(left > 0)


if __name__ == "__main__":
    sys.exit(main())
