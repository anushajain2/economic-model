"""Spot text that appeals to evidence from outside Ripple.

Ripple's explanations may rest only on its own numbers, so these phrases are rejected.
"""

import re

_OUTSIDE_EVIDENCE = re.compile(
    r"\bstudies\b|\bstud(?:y|ies) (?:shows?|finds?|found|suggests?)\b|\bresearch(?:ers)?\b"
    r"|\baccording to\b|\bsurveys? (?:shows?|finds?|found)\b|\beconomists?\b|\bexperts?\b"
    r"|\bdata shows?\b|\breport(?:s|ed)?\b|\bon average,? americans\b",
    re.IGNORECASE,
)


def appeals_to_evidence(text: str) -> bool:
    """Whether the text leans on studies, experts, reports and the like."""
    return _OUTSIDE_EVIDENCE.search(text) is not None
