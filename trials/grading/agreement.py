"""Whether an AI grader agrees with people as well as people agree with each other."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from ripple_engine.conventions import FloatArray
from ripple_engine.types import IntArray

from trials.models import RATINGS, Grade

SLACK = 0.05  # how much less the AI grader may agree
FEWEST = 10  # pairs needed before any agreement means something


def weighted_kappa(first: IntArray, second: IntArray, levels: int = len(RATINGS)) -> float:
    """kappa = 1 - (disagreement seen) / (disagreement expected by chance).

    Disagreement is the distance between two ratings, so being two steps apart counts twice. When
    chance would give none, because everyone always gives the same rating, kappa is 1.
    """
    seen = float(np.abs(first - second).mean())
    one = np.bincount(first, minlength=levels) / first.size
    two = np.bincount(second, minlength=levels) / second.size
    apart = np.abs(np.arange(levels)[:, None] - np.arange(levels))
    expected = float(one @ apart @ two)
    return 1 - seen / expected if expected > 0 else 1.0


def rank_correlation(first: FloatArray, second: FloatArray) -> float:
    """Spearman: correlation of ranks, where ties share their average rank. NaN without spread."""
    ranks = [pd.Series(values).rank().to_numpy() for values in (first, second)]
    if min(rank.std() for rank in ranks) == 0:
        return float("nan")
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])


@dataclass(frozen=True)
class Agreement:
    group: str
    people_pairs: int
    people: float  # kappa between two people
    mixed_pairs: int
    mixed: float  # kappa between the AI grader and a person
    minutes: float  # rank correlation of check and fix minutes, AI grader and person
    trusted: bool


def agreement(grades: Sequence[Grade], group_of: Mapping[str, str]) -> list[Agreement]:
    """By group of activities. group_of: by target id.

    The AI grader is trusted where it agrees with people at least as well as they agree with each
    other, less 0.05. With too few pairs to tell, it isn't.
    """
    by_target: dict[str, list[Grade]] = {}
    for grade in grades:
        by_target.setdefault(grade.target_id, []).append(grade)
    pairs: dict[str, dict[str, list[tuple[Grade, Grade]]]] = {}
    for target in sorted(by_target):
        kinds = pairs.setdefault(group_of[target], {"people": [], "mixed": []})
        people = sorted(
            (one for one in by_target[target] if one.grader_kind == "human"),
            key=lambda one: one.grader_id,
        )
        machines = [one for one in by_target[target] if one.grader_kind == "llm"]
        if len(people) > 1:
            kinds["people"].append((people[0], people[1]))
        if people and machines:
            kinds["mixed"].append((machines[0], people[0]))
    found = []
    for group, kinds in sorted(pairs.items()):
        among_people, mixed = _kappa(kinds["people"]), _kappa(kinds["mixed"])
        enough = min(len(kinds["people"]), len(kinds["mixed"])) >= FEWEST
        found.append(
            Agreement(
                group,
                len(kinds["people"]),
                among_people,
                len(kinds["mixed"]),
                mixed,
                _minutes(kinds["mixed"]),
                enough and mixed >= among_people - SLACK,
            )
        )
    return found


def _kappa(pairs: Sequence[tuple[Grade, Grade]]) -> float:
    if not pairs:
        return float("nan")
    codes = np.array([[RATINGS.index(one.rating) for one in pair] for pair in pairs])
    return weighted_kappa(codes[:, 0], codes[:, 1])


def _minutes(pairs: Sequence[tuple[Grade, Grade]]) -> float:
    if len(pairs) < 2:
        return float("nan")
    spent = np.array([[one.check_minutes + one.fix_minutes for one in pair] for pair in pairs])
    return rank_correlation(spent[:, 0], spent[:, 1])


def to_review(grades: Sequence[Grade], controls: frozenset[str]) -> list[str]:
    """People's answers that a grader rated below "small fixes": the sample or grader is off."""
    poor = {one.target_id for one in grades if RATINGS.index(one.rating) > 1}
    return sorted(poor & controls)
