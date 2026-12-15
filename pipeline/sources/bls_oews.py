"""Occupational employment and wages, by industry and state."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bls_oews",
    title="Occupational employment and wages, by industry and state",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.bls.gov/oes/special-requests/oesm23all.zip",),
    release="2023-05",
    by_hand=True,
)
