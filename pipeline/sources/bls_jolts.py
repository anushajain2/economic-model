"""Job openings and labor turnover."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bls_jolts",
    title="Job openings and labor turnover",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://download.bls.gov/pub/time.series/jt/jt.data.1.AllItems",),
    release="2026-12",
    by_hand=True,
)
