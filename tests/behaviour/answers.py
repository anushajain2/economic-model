"""Valid answers for each situation, for a stand-in AI to give."""

from typing import Any

from ripple_engine.conventions import CategoryGroup, Situation

from behaviour.actions import ANSWERS, Copes, LosesJob, SpendsOnce, SpendsRegularly

GROUPS = [one.name.lower() for one in CategoryGroup if one < CategoryGroup.HOUSING]
WHY = "Money is tight, so they give up treats first."


def household(situation: Situation, cut: float = 0.2, **changes: object) -> dict[str, Any]:
    shape = ANSWERS[situation]
    found: dict[str, Any] = {"reasoning": WHY}
    if shape is SpendsOnce:
        return found | {"spend_share": [0.3, 0.1, 0.1, 0.0]} | changes
    if shape is SpendsRegularly:
        return found | {"spend_share": [0.5, 0.6, 0.6, 0.6]} | changes
    found["cut_share"] = {name: [cut] * 4 for name in GROUPS}
    if issubclass(shape, Copes):
        found |= {"partner_more_hours": 0.2, "partner_start_search": 0.1}
    if issubclass(shape, LosesJob):
        found |= {
            "reservation": [0.95, 0.9, 0.85, 0.8, 0.8, 0.75, 0.75, 0.7],
            "stop_search": [0.02] * 8,
            "retrain": 0.1,
            "move": 0.05,
            "early_claim": 0.0,
        }
    return found | changes


def company(**changes: object) -> dict[str, Any]:
    return {
        "reasoning": "Staff leave often, so posts can stay empty.",
        "layoffs": 0.3, "freezes": 0.4, "redeployment": 0.3,
        "prices": 0.5, "raises": 0.1, "investment": 0.2, "tax_response": 0.4,
    } | changes  # fmt: skip
