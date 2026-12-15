"""Consumer prices by category, monthly."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bls_cpi",
    title="Consumer prices by category, monthly",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://download.bls.gov/pub/time.series/cu/cu.data.0.Current",),
    release="2026-12",
    by_hand=True,
    checks_only=True,
)
