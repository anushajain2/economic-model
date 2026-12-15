"""Occupations that need a licence, by state."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="rules_licensing",
    title="Occupations that need a licence, by state",
    publisher="State licensing boards",
    source_type=SourceType.LAW,
    urls=(),
    release="2024",
    notes="Typed in by hand from the law, with the section and the date it took effect.",
)
