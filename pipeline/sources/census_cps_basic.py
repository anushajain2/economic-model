"""Current Population Survey monthly files, for following people from month to month."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

_YEARS = (2022, 2023, 2024)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_FOLDER = "https://www2.census.gov/programs-surveys/cps/datasets"

SOURCE = Source(
    id="census_cps_basic",
    title="Current Population Survey monthly records",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=tuple(
        f"{_FOLDER}/{year}/basic/{month}{str(year)[2:]}pub.csv"
        for year in _YEARS
        for month in _MONTHS
    ),
    release="2022-2024",
)
