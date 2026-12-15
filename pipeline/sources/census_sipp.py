"""Survey of Income and Program Participation."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="census_sipp",
    title="Survey of Income and Program Participation",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=("https://www2.census.gov/programs-surveys/sipp/data/datasets/2024/pu2024_csv.zip",),
    release="2024",
    notes="Asks about the year before.",
)
