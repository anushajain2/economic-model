"""Consumer Expenditure Survey public-use records."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bls_ce_pumd",
    title="Consumer Expenditure Survey public-use records",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=(
        "https://www.bls.gov/cex/pumd/data/csv/intrvw23.zip",
        "https://www.bls.gov/cex/pumd/data/csv/diary23.zip",
    ),
    release="2023",
    by_hand=True,
)
