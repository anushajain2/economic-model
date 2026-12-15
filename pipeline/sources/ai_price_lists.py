"""Prices posted by AI providers."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="ai_price_lists",
    title="Prices posted by AI providers",
    publisher="AI providers",
    source_type=SourceType.PRICE_LIST,
    urls=(),
    release="2026-12",
    licence="Facts from public price pages",
    notes="Kept in prices/ai_price_lists.yaml, each with its date and address.",
)
