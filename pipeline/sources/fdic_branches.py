"""Bank branches by year."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="fdic_branches",
    title="Bank branches by year",
    publisher="Federal Deposit Insurance Corporation",
    source_type=SourceType.ADMINISTRATIVE,
    urls=("https://banks.data.fdic.gov/api/summary",),
    release="2026-12",
    checks_only=True,
    notes="The address answers with the fields asked for: year and branches.",
)
