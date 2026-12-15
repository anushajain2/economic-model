"""Every data source Ripple may use, each declared once in its own module in this folder."""

import importlib
import pkgutil
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from ripple_engine.conventions import SourceType

BASE_YEAR = 2023  # the latest year with industry, import, job and household tables to match

PUBLIC_DOMAIN = "US government work, public domain"
_ID = re.compile(r"^[a-z][a-z0-9_]*$")


class SourceError(ValueError):
    """A source isn't declared properly."""


@dataclass(frozen=True)
class Source:
    """One publisher's dataset, pinned to a release.

    urls point straight at files, never at a search page. sha256 is empty until the first
    download has been recorded. by_hand marks publishers that turn away automatic downloads, so
    a person saves the files. checks_only marks data used to test the model against past events,
    which the model itself never reads.
    """

    id: str
    title: str
    publisher: str
    source_type: SourceType
    urls: tuple[str, ...]
    release: str
    licence: str = PUBLIC_DOMAIN
    sha256: dict[str, str] = field(default_factory=dict)
    drop_columns: tuple[str, ...] = ()
    notes: str = ""
    by_hand: bool = False
    checks_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source_type, SourceType):
            raise SourceError(f"{self.id}: {self.source_type!r} isn't an allowed kind of evidence")
        if not _ID.fullmatch(self.id):
            raise SourceError(f"{self.id!r} isn't a valid id")
        for name in ("title", "publisher", "release", "licence"):
            if not getattr(self, name).strip():
                raise SourceError(f"{self.id}: {name} is missing")
        if len(set(self.files)) != len(self.urls):
            raise SourceError(f"{self.id}: two files would be saved under one name")
        if any(not url.startswith("https://") for url in self.urls):
            raise SourceError(f"{self.id}: every address must start with https://")

    @property
    def files(self) -> dict[str, str]:
        """Address by file name, in the order declared."""
        return {PurePosixPath(urlsplit(url).path).name: url for url in self.urls}


@cache
def load_sources() -> tuple[Source, ...]:
    """Every declared source, by id. Each module's SOURCE must carry the module's own name."""
    found = []
    for module in pkgutil.iter_modules(__path__):
        source = importlib.import_module(f"{__name__}.{module.name}").SOURCE
        if source.id != module.name:
            raise SourceError(f"{module.name}.py declares {source.id!r}")
        found.append(source)
    return tuple(sorted(found, key=lambda source: source.id))


def get_source(source_id: str) -> Source:
    for source in load_sources():
        if source.id == source_id:
            return source
    raise SourceError(f"no source called {source_id!r}")
