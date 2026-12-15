"""Supply, use and import tables by industry."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_io_summary",
    title="Supply, use and import tables by industry",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://apps.bea.gov/industry/release/zip/SUPPLY-USE.zip",
        "https://apps.bea.gov/industry/xls/io-annual/ImportMatrices_Before_Redefinitions_SUM_1997-2023.xlsx",
    ),
    release="2026-09",
    notes="The newest import table at a fixed address covers 2023. Import shares by buyer come "
    "from that year and are scaled to the base year's import totals.",
)
