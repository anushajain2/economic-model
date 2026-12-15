"""Bank tellers by year."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="historical_tellers",
    title="Bank tellers by year",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.bls.gov/oes/special-requests/oesm23nat.zip",),
    release="2023-05",
    by_hand=True,
    checks_only=True,
    notes="One file a year. Earlier years must be added before this check can run.",
)
