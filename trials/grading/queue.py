"""What graders get: anonymous outputs, people's answers mixed in, and enough second opinions."""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from trials.models import Attempt, HumanBaseline, System, WorkSample

CONTROLS = 0.10  # of each queue, people's own answers
HUMAN = 0.25  # of outputs, also graded by a person
TWICE = 0.10  # of those, by a second person
REMOVED = "[removed]"


@dataclass(frozen=True)
class Item:
    """One thing to grade. Nothing in it says who made it."""

    id: str
    sample_id: str
    work_order: str
    grading_guide: str
    files: tuple[tuple[str, str], ...]  # new name and contents


@dataclass(frozen=True)
class Queue:
    items: tuple[Item, ...]
    targets: Mapping[str, str]  # item id to the attempt or baseline it stands for; never shown
    controls: frozenset[str]  # item ids of people's answers


def scrub(text: str, names: Iterable[str]) -> str:
    """Take every name out of a text, whatever its capitals."""
    for name in sorted(set(names), key=lambda one: (-len(one), one)):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", REMOVED, text, flags=re.IGNORECASE)
    return text


def telling_names(systems: Sequence[System]) -> set[str]:
    """Words that would give a system away: its id, version, provider, and the version's family."""
    found = {word for one in systems for word in (one.id, one.version, one.provider)}
    family = {re.split(r"[-_./: ]", one.version)[0] for one in systems}
    return {word for word in found | family if len(word) > 2}


def build_queue(
    samples: Sequence[WorkSample],
    attempts: Sequence[Attempt],
    baselines: Sequence[HumanBaseline],
    contents: Mapping[str, Mapping[str, str]],
    systems: Sequence[System],
    rng: np.random.Generator,
) -> Queue:
    """Shuffle attempts with enough people's answers to make up a tenth of the queue.

    contents: files by attempt or baseline id. Files are renamed, and names that would give a
    system away are removed from them.
    """
    wanted = round(len(attempts) * CONTROLS / (1 - CONTROLS))
    if wanted > len(baselines):
        raise ValueError(f"{wanted} people's answers are needed, and there are {len(baselines)}")
    picked = rng.permutation(len(baselines))[:wanted]
    everything = [(one.id, one.sample_id, False) for one in attempts]
    everything += [(baselines[i].id, baselines[i].sample_id, True) for i in sorted(picked)]
    by_id = {sample.id: sample for sample in samples}
    names = telling_names(systems)
    items, targets, controls = [], {}, set()
    for place, index in enumerate(rng.permutation(len(everything))):
        target, sample_id, control = everything[index]
        sample, item_id = by_id[sample_id], f"item-{place + 1:05d}"
        files = tuple(
            (f"output_{i + 1}{_ending(name)}", scrub(text, names))
            for i, (name, text) in enumerate(sorted(contents[target].items()))
        )
        items.append(Item(item_id, sample_id, sample.work_order, sample.grading_guide, files))
        targets[item_id] = target
        if control:
            controls.add(item_id)
    return Queue(tuple(items), targets, frozenset(controls))


def _ending(name: str) -> str:
    found = re.search(r"\.[A-Za-z0-9]{1,5}$", name)
    return found.group().lower() if found else ""


def people_grade(
    attempts: Sequence[Attempt], activity_of: Mapping[str, str], rng: np.random.Generator
) -> tuple[set[str], set[str]]:
    """Attempts people grade, and those two people grade.

    A quarter of each activity and system's attempts, at least one, and a tenth of those overall.
    activity_of: by sample id.
    """
    groups: dict[tuple[str, str], list[str]] = {}
    for one in attempts:
        groups.setdefault((activity_of[one.sample_id], one.system_id), []).append(one.id)
    once: list[str] = []
    for key in sorted(groups):
        ids = sorted(groups[key])
        count = max(1, round(HUMAN * len(ids)))
        once += [ids[i] for i in rng.choice(len(ids), size=count, replace=False)]
    second = max(1, round(TWICE * len(once))) if once else 0
    twice = {once[i] for i in rng.choice(len(once), size=second, replace=False)} if once else set()
    return set(once), twice
