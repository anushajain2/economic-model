"""Make, use and import tables by industry."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_io_summary",
    title="Make, use and import tables by industry",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://apps.bea.gov/industry/iTables%20Static%20Files/AllTablesIO.zip",
        "https://apps.bea.gov/industry/xls/io-annual/ImportMatrices_Before_Redefinitions_SUM_1997-2023.xlsx",
    ),
    release="2024-09",
    notes="Make and use tables at producers' prices, and who buys imports, up to 2023.",
)
