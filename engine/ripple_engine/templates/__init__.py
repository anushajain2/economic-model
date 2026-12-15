"""Ready-made sentences, used when no language model is available or its text is rejected."""

FELL, ROSE = "fell", "rose"

CHANGED = "{label} {direction} by {value}."
UNCHANGED = "{label}: no change from the baseline."
PART = "{label}, which {direction} by {value}"
WORKED_OUT_FROM = " This is worked out from {parts}."
BECAUSE = " This is mainly because of {parts}."
ASSUMPTIONS = " It also rests on these assumptions: {labels}."

# Sources have no change to describe.
SOURCES = {
    "data": "{label}: this comes straight from source data, listed in this panel.",
    "trial": "{label}: this was measured by giving AI systems real work samples.",
    "reasoning": "{label}: this comes from written reasoning, shown in this panel.",
    "assumption": "{label}: this is an assumption, not a measurement.",
}
