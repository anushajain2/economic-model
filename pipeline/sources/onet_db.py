"""O*NET occupational database."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="onet_db",
    title="O*NET occupational database",
    publisher="US Department of Labor",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.onetcenter.org/dl_files/database/db_29_0_text.zip",),
    release="29.0",
    licence="Creative Commons Attribution 4.0: credit the US Department of Labor",
)
