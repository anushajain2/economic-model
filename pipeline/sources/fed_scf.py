"""Survey of Consumer Finances."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="fed_scf",
    title="Survey of Consumer Finances",
    publisher="Federal Reserve Board",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=(
        "https://www.federalreserve.gov/econres/files/scfp2022excel.zip",
        "https://www.federalreserve.gov/econres/files/scf2022s.zip",
    ),
    release="2022",
    notes="The survey before the base year. A newer one covers 2025.",
)
