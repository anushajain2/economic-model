"""The record of exactly which data a build used, and the rule on what counts as evidence."""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from ripple_engine.conventions import SourceType
from ripple_engine.types import NonEmpty, Record

from pipeline.download import RETRIEVED_FILE, checksum
from pipeline.sources import Source

# Words in a title that mean somebody else's conclusions or predictions, not a measurement.
NOT_EVIDENCE = re.compile(
    r"\b(forecasts?|projections?|projected|outlook for|estimated effects?|exposure (score|index)"
    r"|white ?paper|report|study)\b",
    re.IGNORECASE,
)


class EvidenceRuleError(ValueError):
    """A source isn't raw data, law, posted prices or Ripple's own measurement."""


class FileRecord(Record):
    name: NonEmpty
    sha256: NonEmpty
    url: str | None  # where it was downloaded, or None for files kept in the repository


class ManifestEntry(Record):
    id: NonEmpty
    title: NonEmpty
    publisher: NonEmpty
    source_type: SourceType
    release: NonEmpty
    licence: NonEmpty
    retrieved: str | None  # the day, or None for files kept in the repository
    files: tuple[FileRecord, ...]
    uncited: tuple[str, ...] = ()  # law files without a citation or a date
    checks_only: bool = False


class Manifest(Record):
    sources: tuple[ManifestEntry, ...]

    def render(self) -> str:
        """The same text for the same inputs, every time."""
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def build_manifest(sources: Sequence[Source], files: Mapping[str, Sequence[Path]]) -> Manifest:
    """Describe every source, in order of id. files: the files read, by source id."""
    entries = []
    for source in sorted(sources, key=lambda one: one.id):
        paths = sorted(files.get(source.id, ()), key=lambda path: path.as_posix())
        uncited: tuple[str, ...] = ()
        if source.source_type is SourceType.LAW:
            uncited = tuple(path.name for path in paths if not _cited(path))
        entries.append(
            ManifestEntry(
                id=source.id,
                title=source.title,
                publisher=source.publisher,
                source_type=source.source_type,
                release=source.release,
                licence=source.licence,
                retrieved=_retrieved(paths),
                files=tuple(
                    FileRecord(
                        name=path.name, sha256=checksum(path), url=source.files.get(path.name)
                    )
                    for path in paths
                ),
                uncited=uncited,
                checks_only=source.checks_only,
            )
        )
    return Manifest(sources=tuple(entries))


def _cited(path: Path) -> bool:
    needed = (r"^citation: *\S", r"^effective: *\S")
    return all(re.search(pattern, path.read_text(), re.MULTILINE) for pattern in needed)


def _retrieved(paths: Sequence[Path]) -> str | None:
    note = paths[0].with_name(RETRIEVED_FILE) if paths else None
    return str(json.loads(note.read_text())["retrieved"]) if note and note.is_file() else None


def check_evidence_rule(manifest: Manifest) -> None:
    """Raise if any source is something other than raw data, law, prices or own measurement."""
    for entry in manifest.sources:
        if found := NOT_EVIDENCE.search(entry.title):
            raise EvidenceRuleError(f"{entry.id}: {found.group()!r} isn't evidence Ripple may use")
        if entry.uncited:
            names = ", ".join(entry.uncited)
            raise EvidenceRuleError(f"{entry.id}: no citation or date in {names}")
