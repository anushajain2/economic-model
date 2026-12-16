"""Business Trends and Outlook Survey answers about AI by sector.

The question was reworded in November 2025. This file has the answers to the first wording.
"""

from ripple_engine.conventions import SourceType

from pipeline.sources import Source

SOURCE = Source(
    id="census_btos",
    title="Business Trends and Outlook Survey answers about AI by sector",
    publisher="Census Bureau",
    source_type=SourceType.STATISTICAL_TABLE,
    urls=("https://www.census.gov/hfp/btos/downloads/AI%20Core%20Questions.xlsx",),
    release="2025-10",
)
