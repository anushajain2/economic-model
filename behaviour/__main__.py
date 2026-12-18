"""Work out how people and companies behave: `python -m behaviour <step>`.

Steps that cost money need a dollar limit. Nothing is paid for twice: answers are kept, and each
step carries on where the last one stopped.
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ripple_engine.params import build_params
from ripple_engine.store import pack, unpack
from ripple_engine.types import ExposureArrays, PolicyArrays, SnapshotVersions, SourceRecord

from behaviour import calibrate as cal
from behaviour import moments
from behaviour.actions import ANSWERS, Choice
from behaviour.checks import in_words, repair, shapes, violations
from behaviour.company import (
    CompanyAnswer,
    company_table,
    industry_facts,
    odd_signs,
    reason_company,
    told,
)
from behaviour.package import Question, household_tables, policy_arrays, questions
from behaviour.reason import RUNS, Notebook, Reasoned, middle, reason_household
from behaviour.situations import Homes, describe_homes, situation_facts, situation_words
from behaviour.types import Types, find_types, name_of
from pipeline.build import BaseYearData
from pipeline.download import saved_files
from pipeline.parse import load
from pipeline.registry import load_registry
from pipeline.release import SOURCES, assemble, load_base
from trials.keys import KEYS_FILE, load_keys
from trials.models import Usage
from trials.prices import cost, price_on, read_prices
from trials.runner.adapters.base import Adapter
from trials.runner.systems import connect, read_systems
from trials.wallet import Wallet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW, TIDY, BASE = DATA / "raw", DATA / "interim" / "tidy", DATA / "interim" / "base"
EXPOSURE = DATA / "interim" / "trials" / "exposure.npz"
ANSWERED, RESULTS = DATA / "behaviour", DATA / "interim" / "behaviour"
AT_ONCE = 16  # requests
SEED = 1

# What the survey files in use don't show. Said in the report, so nobody has to guess.
NOT_MEASURED = (
    "savings drawn after losing a job: the survey only records savings once a year",
    "spending of one-off payments: the 2020 questions aren't in the files used",
    "companies passing on costs: no source gives unit costs by industry and year",
)

Job = Callable[[], tuple[Reasoned[Any], tuple[Usage, ...]]]


def say(text: str) -> None:
    sys.stdout.write(text + "\n")


def _params() -> dict[str, float]:
    return {one.id: one.value for one in load_registry(ROOT / "params" / "registry.yaml").root}


def _people() -> tuple[BaseYearData, Homes, Types]:
    base = load_base(BASE)
    homes = describe_homes(base)
    return base, homes, find_types(homes.keys)


def _connect() -> tuple[Adapter, Callable[[Usage], float]]:
    name = yaml.safe_load((ROOT / "config" / "llm.yaml").read_text())["reason"]
    system = next(one for one in read_systems() if one.id == name)
    price = price_on(read_prices(), system.version, date.today())
    return connect(system), lambda usage: cost(usage, price)


def _pay_for(
    jobs: Iterable[Job], book: Notebook, wallet: Wallet, price: Callable[[Usage], float]
) -> int:
    """Run jobs several at a time and keep every answer. Returns how many were left undone."""
    left = 0
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for group in batched(jobs, AT_ONCE):
            if not wallet.can_spend():
                left += len(group)
                continue
            for found, usage in pool.map(lambda job: job(), group):
                wallet.pay(sum(map(price, usage)))
                book.save(found)
                if found.needs_review:
                    say(f"review   {found.name}: {'; '.join(found.problems)}")
    say(f"spent ${wallet.spent:.2f}, with {left} questions left")
    return left


# --- steps ---


def plan() -> int:
    """What there is to ask, and how much of it is done."""
    base, homes, types = _people()
    book = Notebook(ANSWERED)
    asked = [one.name for one in questions(types, homes)] + list(base.industries)
    done = sum(map(book.has, asked))
    say(f"{len(types.keys)} types of household and {len(base.industries)} industries")
    say(f"{done} of {len(asked)} questions answered, each asked {RUNS} times")
    say("try a small --max-dollars first: the step then shows what it spent")
    return 0


def households(dollars: float) -> int:
    _, homes, types = _people()
    book, params = Notebook(ANSWERED), _params()
    adapter, price = _connect()

    def job(one: Question) -> Job:
        key = types.keys[one.row]
        facts = situation_facts(key, one.situation, homes)
        words = situation_words(one.situation, params)
        return lambda: reason_household(adapter, one.name, key, one.situation, facts, words)

    todo = (one for one in questions(types, homes) if not book.has(one.name))
    return _pay_for(map(job, todo), book, Wallet(dollars), price)


def companies(dollars: float) -> int:
    base, book = load_base(BASE), Notebook(ANSWERED)
    exposure = unpack(ExposureArrays, EXPOSURE.read_bytes())
    table = industry_facts(base, load(TIDY))
    adapter, price = _connect()

    def job(place: int) -> Job:
        facts = told(base, exposure, table.iloc[place], place)
        return lambda: reason_company(adapter, base.industries[place], facts)

    todo = (i for i, name in enumerate(base.industries) if not book.has(name))
    return _pay_for(map(job, todo), book, Wallet(dollars), price)


def again(dollars: float) -> int:
    """Ask once more where an answer doesn't fit with those for similar households."""
    base, homes, types = _people()
    book, params = Notebook(ANSWERED), _params()
    broken = violations(_policies(base, homes, types, book))
    found = {(one.row, one.situation): one for one in broken}
    adapter, price = _connect()

    def job(one: Question) -> Job:
        key, wrong = types.keys[one.row], found[one.row, one.situation]
        facts = situation_facts(key, one.situation, homes)
        words, problem = situation_words(one.situation, params), in_words(wrong, types.keys)

        def run() -> tuple[Reasoned[Any], tuple[Usage, ...]]:
            answer, usage = reason_household(
                adapter, one.name, key, one.situation, facts, words, problem
            )
            return answer.model_copy(update={"asked_again": True}), usage

        return run

    todo = (
        one
        for one in questions(types, homes)
        if (one.row, one.situation) in found
        and not book.read(one.name, ANSWERS[one.situation]).asked_again
    )
    return _pay_for(map(job, todo), book, Wallet(dollars), price)


def approve(name: str, by: str) -> int:
    """Record that a person read an answer, after correcting its file if needed."""
    book = Notebook(ANSWERED)
    shape: type[Choice] = CompanyAnswer
    for situation, answers in ANSWERS.items():
        if name.endswith(f".{situation.name.lower()}"):
            shape = answers
    found = book.read(name, shape)
    if not found.runs:
        raise ValueError(f"{name} has no answer yet: add one to its file under data/behaviour")
    book.save(found.model_copy(update={"reviewed_by": by}))
    return 0


def _policies(base: BaseYearData, homes: Homes, types: Types, book: Notebook) -> PolicyArrays:
    company = company_table([book.read(one, CompanyAnswer) for one in base.industries])
    tables = household_tables(len(types.keys), questions(types, homes), book.read)
    return policy_arrays(types, tables, company)


def results() -> int:
    """Put everything in order, compare with the surveys, and write what the model reads."""
    base, homes, types = _people()
    book = Notebook(ANSWERED)
    raw = _policies(base, homes, types, book)
    odd = odd_signs(raw.company, industry_facts(base, load(TIDY)))
    ordered, changed = repair(raw, np.maximum(types.homes, 1).astype(float))
    if wrong := shapes(ordered):
        raise ValueError("; ".join(wrong))

    jobs, spending = (saved_files(name, RAW) for name in ("census_cps_basic", "bls_ce_pumd"))
    measured = moments.for_calibration(jobs, spending, SEED)
    exposure = unpack(ExposureArrays, EXPOSURE.read_bytes())
    versions = SnapshotVersions(data="2000.1", trials="0.0", behaviour="0.0")  # never published
    snapshot = assemble(base, exposure, ordered, versions, _sources())
    scenario = cal.quiet_scenario(versions)
    registry = load_registry(ROOT / "params" / "registry.yaml")
    replay = cal.replay_of(snapshot, scenario, build_params(registry, scenario), SEED)
    mix = cal.cell_mix(types.keys, homes.keys, homes.weight)
    fitted = cal.calibrate(ordered, measured, replay, mix)
    final, changed_after = repair(fitted.policies, np.maximum(types.homes, 1).astype(float))
    checked = cal.held_out_check(replay(final)[0], moments.for_checking(jobs, SEED))

    report = {
        "types": len(types.keys),
        "companies_to_look_at": odd,
        "put_in_order": [name_of(types.keys[row]) for row in changed],
        "put_in_order_after_fitting": [name_of(types.keys[row]) for row in changed_after],
        "converged": fitted.converged,
        "rounds": fitted.rounds,
        "largest_shift": max(float(np.abs(one).max()) for one in fitted.shifts.parts()),
        "reasoning_to_look_at": fitted.to_review,
        "shifts": {name: one.tolist() for name, one in vars(fitted.shifts).items()},
        "held_out_year": vars(checked) | {"passed": checked.passed},
        "not_measured": NOT_MEASURED,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "policies.npz").write_bytes(pack(final))
    (RESULTS / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (RESULTS / "reasoning.json").write_text(json.dumps(_texts(base, homes, types, book)) + "\n")
    say(json.dumps({k: v for k, v in report.items() if k != "shifts"}, indent=1))
    return 0 if fitted.converged and checked.passed else 1


def _texts(
    base: BaseYearData, homes: Homes, types: Types, book: Notebook
) -> dict[str, dict[str, str]]:
    """The explanation nearest the middle of the runs, for the app to show."""
    return {
        "households": {
            one.name: middle(book.read(one.name, ANSWERS[one.situation]).runs).reasoning
            for one in questions(types, homes)
        },
        "companies": {
            name: middle(book.read(name, CompanyAnswer).runs).reasoning for name in base.industries
        },
    }


def _sources() -> list[SourceRecord]:
    """Names only: this snapshot is thrown away after the comparison."""
    names = sorted({name for group in SOURCES.values() for name in group})
    return [
        SourceRecord.model_validate(
            {
                "id": name,
                "title": name,
                "source_type": "ripple_measurement",
                "release": "0",
                "sha256": {},
            }
        )
        for name in names
    ]


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m behaviour", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)

    def step(command: str, text: str, /, **options: type) -> None:
        found = steps.add_parser(command, help=text)
        for option, kind in options.items():
            found.add_argument(f"--{option.replace('_', '-')}", type=kind, required=True)

    step("plan", "count the questions, asked and unasked")
    step("households", "ask what households would do", max_dollars=float)
    step("companies", "ask what companies would do", max_dollars=float)
    step("again", "ask once more where answers don't fit together", max_dollars=float)
    step("approve", "record that you read an answer", question=str, name=str)
    step("results", "compare with surveys and write what the model reads")
    given = parser.parse_args(arguments)
    match given.step:
        case "plan":
            left = plan()
        case "households":
            left = households(given.max_dollars)
        case "companies":
            left = companies(given.max_dollars)
        case "again":
            left = again(given.max_dollars)
        case "approve":
            left = approve(given.question, given.name)
        case _:
            left = results()
    return int(left > 0)


if __name__ == "__main__":
    load_keys(ROOT / KEYS_FILE)
    sys.exit(main())
