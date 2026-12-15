"""Retail gasoline prices, weekly."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="eia_gasoline",
    title="Retail gasoline prices, weekly",
    publisher="Energy Information Administration",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.eia.gov/dnav/pet/hist_xls/EMM_EPMR_PTE_NUS_DPGw.xls",),
    release="2026-12",
    checks_only=True,
)
