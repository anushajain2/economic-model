"""Federal and state income and payroll tax rules."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="rules_tax",
    title="Federal and state income and payroll tax rules",
    publisher="Internal Revenue Service and state revenue departments",
    source_type=SourceType.LAW,
    urls=(),
    release="2024",
    notes="Typed in by hand from the law, with the section and the date it took effect.",
)
