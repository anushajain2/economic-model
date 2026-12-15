"""American Community Survey public-use records, one year."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="census_acs_pums",
    title="American Community Survey public-use records, one year",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=(
        "https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_hus.zip",
        "https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_pus.zip",
    ),
    release="2023",
)
