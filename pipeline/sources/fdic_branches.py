"""Bank branches by year."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="fdic_branches",
    title="Bank branches by year",
    publisher="Federal Deposit Insurance Corporation",
    source_type=SourceType.ADMINISTRATIVE,
    urls=(
        "https://api.fdic.gov/banks/summary?filters=YEAR:%5B%221999%22%20TO%20%222008%22%5D"
        "&fields=YEAR,STNAME,CB_SI,BRANCHES&limit=10000&format=json",
    ),
    release="2026-12",
    checks_only=True,
)
