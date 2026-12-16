"""Bank tellers by year."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="historical_tellers",
    title="Bank tellers by year",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_TABLE,
    # From the first year with today's kind of job codes to the last before banking by phone,
    # which is a different change from the one being checked.
    urls=(
        "https://www.bls.gov/oes/special-requests/oes99nat.zip",
        "https://www.bls.gov/oes/special-requests/oesm08nat.zip",
    ),
    release="2008-05",
    by_hand=True,
    checks_only=True,
)
