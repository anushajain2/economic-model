"""Price levels by state and metropolitan area."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_rpp",
    title="Price levels by state and metropolitan area",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://apps.bea.gov/regional/zip/SARPP.zip",
        "https://apps.bea.gov/regional/zip/MARPP.zip",
    ),
    release="2026-12",
)
