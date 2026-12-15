"""Build the data: `python -m pipeline <step>`."""

import argparse
import sys
from pathlib import Path

from ripple_engine.conventions import SourceType

from pipeline.download import DownloadError, download, record_checksums, verify
from pipeline.laws import FAMILIES, read_laws, unfinished
from pipeline.manifest import build_manifest, check_evidence_rule
from pipeline.sources import Source, load_sources
from pipeline.states import STATES

ROOT = Path(__file__).resolve().parents[1]
DATA, RULES = ROOT / "data", ROOT / "rules"
RAW, MANIFEST = DATA / "raw", DATA / "manifest.json"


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


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    fetch = steps.add_parser("download", help="fetch and check every source")
    fetch.add_argument("--offline", action="store_true", help="only use files already saved")
    steps.add_parser("laws", help="list the law files still to fill in")
    chosen = parser.parse_args(arguments)
    left = download_all(chosen.offline) if chosen.step == "download" else list_laws()
    return int(left > 0)


if __name__ == "__main__":
    sys.exit(main())
