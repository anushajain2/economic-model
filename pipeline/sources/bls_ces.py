"""Jobs by industry, monthly."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bls_ces",
    title="Jobs by industry, monthly",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://download.bls.gov/pub/time.series/ce/ce.data.0.AllCESSeries",
        "https://download.bls.gov/pub/time.series/ce/ce.industry",
    ),
    release="2026-12",
    by_hand=True,
    checks_only=True,
)
