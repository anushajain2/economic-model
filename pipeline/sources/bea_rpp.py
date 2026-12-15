"""Price levels in the metropolitan and other parts of each state."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_rpp",
    title="Price levels in the metropolitan and other parts of each state",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://apps.bea.gov/regional/zip/PARPP.zip",),
    release="2026-12",
)
