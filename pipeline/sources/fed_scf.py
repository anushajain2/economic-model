"""Survey of Consumer Finances."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SURVEY_YEAR = 2022
SOURCE = Source(
    id="fed_scf",
    title="Survey of Consumer Finances",
    publisher="Federal Reserve Board",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=(
        "https://www.federalreserve.gov/econres/files/scfp2022excel.zip",
        "https://www.federalreserve.gov/econres/files/scf2022s.zip",
    ),
    release=str(SURVEY_YEAR),
    notes="The last survey before the base year. The summary file is in 2025 dollars.",
)
