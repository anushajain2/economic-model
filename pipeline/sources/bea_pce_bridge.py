"""Consumer spending by category and the goods and services it buys."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_pce_bridge",
    title="Consumer spending by category and the goods and services it buys",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://apps.bea.gov/industry/release/zip/PCEBridge.zip",),
    release="2026-09",
    by_hand=True,
    notes="The address could not be confirmed. Save the summary-level bridge from the industry "
    "underlying estimates page under this file name.",
)
