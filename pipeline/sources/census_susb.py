"""Companies by size and industry."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="census_susb",
    title="Companies by size and industry",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://www2.census.gov/programs-surveys/susb/tables/2022/us_state_naics_detailedsizes_2022.xlsx",
    ),
    release="2022",
)
