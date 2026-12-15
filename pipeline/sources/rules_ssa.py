"""Social Security retirement benefit rules."""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="rules_ssa",
    title="Social Security retirement benefit rules",
    publisher="Social Security Administration",
    source_type=SourceType.LAW,
    urls=(),
    release="2024",
    notes="Typed in by hand from the law, with the section and the date it took effect.",
)
