"""National income and product accounts, annual."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_nipa",
    title="National income and product accounts, annual",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://apps.bea.gov/national/Release/TXT/NipaDataA.txt",
        "https://apps.bea.gov/national/Release/TXT/SeriesRegister.txt",
        "https://apps.bea.gov/national/Release/TXT/TablesRegister.txt",
    ),
    release="2026-11",
)
