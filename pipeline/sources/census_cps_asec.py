"""Current Population Survey annual supplement."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="census_cps_asec",
    title="Current Population Survey annual supplement",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=("https://www2.census.gov/programs-surveys/cps/datasets/2025/march/asecpub25csv.zip",),
    release="2025-03",
    notes="Asks about income in the year before.",
)
