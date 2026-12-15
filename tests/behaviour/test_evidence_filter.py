import pytest

from behaviour.evidence_filter import evidence_filter

FACTS = {"savings": "$12,400", "weeks": 26, "share": 0.35, "rent": 1850.0, "people": [1, 2]}
ANSWERS = {"spend": {"low": 0.1, "central": 0.2, "high": 0.3}}


@pytest.mark.parametrize(
    "text",
    [
        "They have $12,400 saved, so a cut can wait.",
        "Rent of $1,850 comes first.",
        "Rent of about $1,860 comes first.",
        "With 35% of income going on rent, they cut 20 percent of the rest.",
        "Benefits last 26 weeks.",
        "They worry more than they need to, and wait.",
        "Savings of $12.4k are a cushion.",
    ],
)
def test_text_that_rests_on_the_facts_passes(text: str) -> None:
    assert evidence_filter(text, FACTS, ANSWERS).ok


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("Studies show that people cut back.", "outside"),
        ("According to the Fed, they cut back.", "outside"),
        ("Most people would cut 45% of it.", "45%"),
        ("They have $13,000 saved.", "$13,000"),
        ("Rent of $1,900 comes first.", "$1,900"),
        ("They cut 2.5 times as much.", "2.5"),
    ],
)
def test_text_that_rests_on_anything_else_fails(text: str, why: str) -> None:
    found = evidence_filter(text, FACTS, ANSWERS)
    assert not found.ok
    assert why in found.reason
