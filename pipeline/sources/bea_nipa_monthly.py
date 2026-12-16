"""Real consumer spending by kind, monthly."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bea_nipa_monthly",
    title="National accounts: consumer spending by kind, monthly",
    publisher="Bureau of Economic Analysis",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=(
        "https://apps.bea.gov/national/Release/TXT/NipaDataM.txt",
        "https://apps.bea.gov/national/Release/TXT/SeriesRegister.txt",
    ),
    release="2026-11",
    checks_only=True,
    notes="The monthly file's address follows the yearly one's and hasn't been opened yet.",
)
