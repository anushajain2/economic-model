"""Consumer spending by category and the goods and services it buys."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_pce_bridge",
    title="Consumer spending by category and the goods and services it buys",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://apps.bea.gov/industry/release/xlsx/PCEBridge_Summary.xlsx",),
    release="2026-09",
    by_hand=True,
    notes="The version with 73 commodities.",
)
