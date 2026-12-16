"""Download sources into a local cache, and make sure nothing changes afterwards.

Files are kept in `<cache>/<source id>/<release>/`, with a note of the day they arrived. They
are never committed.
"""

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

import httpx
import yaml

from pipeline.sources import Source, SourceError, get_source

ATTEMPTS = 3
FIRST_WAIT_SECONDS = 2.0
TIMEOUT_SECONDS = 60.0
CHUNK_BYTES = 1 << 20
RETRIEVED_FILE = "retrieved.json"
CHECKSUMS_FILE = Path(__file__).with_name("checksums.yaml")


class DownloadError(RuntimeError):
    """A file couldn't be fetched, or isn't in the cache."""


class ChecksumError(RuntimeError):
    """A file isn't the one that was first recorded."""


def folder_of(source: Source, cache_dir: Path) -> Path:
    return cache_dir / source.id / source.release


def saved_files(source_id: str, cache_dir: Path) -> Path:
    """Where the files of a declared source are kept."""
    return folder_of(get_source(source_id), cache_dir)


def download(
    source: Source,
    cache_dir: Path,
    offline: bool = False,
    client: httpx.Client | None = None,
    today: date | None = None,
    wait: Callable[[float], None] = time.sleep,
) -> list[Path]:
    """The source's files, fetched only if they aren't in the cache yet.

    offline: never open a connection; a missing file is an error. Files a person saved in the
    cache folder count as downloaded.
    """
    folder = folder_of(source, cache_dir)
    missing = {name: url for name, url in source.files.items() if not (folder / name).is_file()}
    if missing and (offline or source.by_hand):
        steps = "\n".join(f"  {url}\n    save as {folder / name}" for name, url in missing.items())
        reason = "must be saved by hand" if source.by_hand else "aren't in the cache"
        raise DownloadError(f"{source.id}: these files {reason}:\n{steps}")
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
        own = client or httpx.Client(follow_redirects=True, timeout=TIMEOUT_SECONDS)
        try:
            for name, url in missing.items():
                _fetch(own, url, folder / name, wait)
        finally:
            if client is None:
                own.close()
    note = folder / RETRIEVED_FILE
    if source.files and not note.is_file():
        note.write_text(json.dumps({"retrieved": (today or date.today()).isoformat()}) + "\n")
    return [folder / name for name in source.files]


def _fetch(client: httpx.Client, url: str, path: Path, wait: Callable[[float], None]) -> None:
    """Save one file, trying again after longer and longer pauses."""
    partial = path.with_name(path.name + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with client.stream("GET", url) as reply:
                reply.raise_for_status()
                if "text/html" in reply.headers.get("content-type", ""):
                    raise DownloadError(f"{url} is a web page, not a data file")
                with partial.open("wb") as file:
                    for chunk in reply.iter_bytes(CHUNK_BYTES):
                        file.write(chunk)
            partial.replace(path)
            return
        except httpx.HTTPError as error:
            partial.unlink(missing_ok=True)
            if attempt == ATTEMPTS:
                raise DownloadError(f"{url} failed {ATTEMPTS} times: {error}") from error
            wait(FIRST_WAIT_SECONDS * 2 ** (attempt - 1))


# --- checksums ---


def checksum(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def recorded_checksums(path: Path = CHECKSUMS_FILE) -> dict[str, dict[str, str]]:
    """Checksums from earlier downloads, by source and file."""
    return (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}


def expected_checksums(
    source: Source, recorded: Mapping[str, Mapping[str, str]] | None = None
) -> dict[str, str]:
    known = recorded_checksums() if recorded is None else recorded
    return {**known.get(f"{source.id}/{source.release}", {}), **source.sha256}


def verify(
    source: Source, files: list[Path], recorded: Mapping[str, Mapping[str, str]] | None = None
) -> None:
    """Raise unless every file matches the checksum recorded when it was first downloaded."""
    if sorted(file.name for file in files) != sorted(source.files):
        raise SourceError(f"{source.id}: expected files {sorted(source.files)}")
    expected = expected_checksums(source, recorded)
    for file in files:
        if file.name not in expected:
            raise ChecksumError(f"{source.id}: {file.name} has no recorded checksum yet")
        if (found := checksum(file)) != expected[file.name]:
            raise ChecksumError(
                f"{source.id}: {file.name} has changed: {found}, not {expected[file.name]}"
            )


def record_checksums(source: Source, files: list[Path], path: Path = CHECKSUMS_FILE) -> list[str]:
    """Record files seen for the first time. Returns their names, which a person should review."""
    recorded = recorded_checksums(path)
    expected = expected_checksums(source, recorded)
    new = {file.name: checksum(file) for file in files if file.name not in expected}
    if new:
        recorded[f"{source.id}/{source.release}"] = expected | new
        path.write_text(yaml.safe_dump(recorded, sort_keys=True))
    return sorted(new)
