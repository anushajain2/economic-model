"""Business Trends and Outlook Survey answers by sector."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="census_btos",
    title="Business Trends and Outlook Survey answers by sector",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.census.gov/hfp/btos/downloads/Sector.xlsx",),
    release="2026-12",
)
