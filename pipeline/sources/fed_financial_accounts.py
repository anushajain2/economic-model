"""Financial Accounts of the United States."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="fed_financial_accounts",
    title="Financial Accounts of the United States",
    publisher="Federal Reserve Board",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.federalreserve.gov/releases/z1/20250911/z1_csv_files.zip",),
    release="2025-09",
    notes="Who owns US company shares, at home and abroad.",
)
