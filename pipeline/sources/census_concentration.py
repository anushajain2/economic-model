"""Share of sales made by the largest companies, by industry."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="census_concentration",
    title="Share of sales made by the largest companies, by industry",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://www2.census.gov/programs-surveys/economic-census/data/2022/sector00/EC2200SIZECONCEN.zip",
    ),
    release="2022",
)
