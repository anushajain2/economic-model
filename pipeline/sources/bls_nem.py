"""Employment by industry and occupation."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="bls_nem",
    title="Employment by industry and occupation",
    publisher="Bureau of Labor Statistics",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.bls.gov/emp/ind-occ-matrix/matrix.xlsx",),
    release="2023",
    by_hand=True,
    drop_columns=("projected", "change"),  # any column whose name holds one of these words
    notes="Use the edition whose base year is 2023. Its later years are forecasts, which are "
    "dropped as the file is read.",
)
