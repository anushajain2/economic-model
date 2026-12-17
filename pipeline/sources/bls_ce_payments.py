"""What households spent around the payments of 2020."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bls_ce_payments",
    title="Consumer Expenditure Survey public-use records for 2020",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_MICRODATA,
    urls=("https://www.bls.gov/cex/pumd/data/comma/intrvw20.zip",),
    release="2020",
    by_hand=True,
    checks_only=True,
)
