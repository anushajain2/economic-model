"""Run the AI trials: `python -m trials <step>`. Steps that cost money need a dollar limit."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from ripple_engine.conventions import FloatArray
from ripple_engine.store import pack
from ripple_engine.types import BoolArray, IntArray

from pipeline.build import BaseYearData
from pipeline.laws import read_laws
from pipeline.parse import load
from pipeline.registry import load_registry
from pipeline.release import load_base
from pipeline.tasks import activity_hours
from trials.aggregate import collect, measure
from trials.archive import Archive, still_to_grade
from trials.grading.agreement import agreement, to_review
from trials.grading.app import Grading
from trials.grading.llm_grader import grade, pick_grader
from trials.grading.queue import Queue, build_queue, people_grade
from trials.limits import licensed_share, limit_discount, read_rules, under
from trials.local_app import serve
from trials.models import HumanBaseline, System
from trials.package import check_anchors, exposure_arrays, join, read_anchors
from trials.prices import cost, price_on, read_prices
from trials.priority import choose_activities, choose_tasks
from trials.reasoned import facts_for, reason_saving, siblings
from trials.runner.harness import Limits, run_attempt
from trials.runner.sandbox import DockerSandbox
from trials.runner.systems import connect, missing_systems, read_systems
from trials.samples.builder import draft_sample
from trials.samples.review_app import Review

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE, BASE, TIDY = DATA / "trials", DATA / "interim" / "base", DATA / "interim" / "tidy"
RESULTS = DATA / "interim" / "trials"
SAMPLES = 4  # for each activity
SEED = 1
PORT = 8040


def say(text: str) -> None:
    sys.stdout.write(text + "\n")


class Wallet:
    """Stops paid work at a limit. Asks before each call, and counts after it."""

    def __init__(self, limit: float) -> None:
        self.limit, self.spent = limit, 0.0

    def can_spend(self, most: float = 0.0) -> bool:
        return self.spent + most < self.limit

    def pay(self, dollars: float) -> None:
        self.spent += dollars


def _settings() -> dict[str, object]:
    found: dict[str, object] = yaml.safe_load((ROOT / "config" / "llm.yaml").read_text())
    return found


def _system(name: object) -> System:
    return next(one for one in read_systems() if one.id == name)


def _params() -> dict[str, float]:
    registry = load_registry(ROOT / "params" / "registry.yaml")
    return {entry.id: entry.value for entry in registry.root}


def _work(base: BaseYearData) -> tuple[FloatArray, BoolArray]:
    """Hours by activity, and which activities are physical."""
    hours = activity_hours(base.tasks, base.labour.emp.sum(axis=0), base.labour.hours)
    return hours, under(base.tasks.activities, read_rules().physical)


# --- steps ---


def plan(count: int) -> int:
    base = load_base(BASE)
    hours, physical = _work(base)
    chosen = choose_activities(hours, physical, count)
    for activity in chosen.order:
        share = hours[activity] / hours.sum()
        say(f"{base.tasks.activities[activity]:24} {share:6.2%}  {base.tasks.titles[activity]}")
    say(f"{len(chosen.order)} activities cover {chosen.share_of_hours:.0%} of hours at a desk")
    return 0


def draft(count: int, dollars: float) -> int:
    """Draft samples for the first `count` activities, where there are too few."""
    base, archive, wallet = load_base(BASE), Archive(ARCHIVE), Wallet(dollars)
    hours, physical = _work(base)
    system = _system(_settings()["draft"])
    adapter, price = connect(system), price_on(read_prices(), system.version, date.today())
    existing = archive.samples()
    by_job = base.labour.emp.sum(axis=0) * base.labour.hours
    failed = 0
    for activity in choose_activities(hours, physical, count).order:
        code = base.tasks.activities[activity]
        made = [one for one in existing if one.activity_id == code]
        kept = {one.task_ids[0] for one in made if one.status != "rejected"}
        for task in choose_tasks(base.tasks, int(activity), by_job, SAMPLES):
            name = base.tasks.tasks[task]
            if name in kept or not wallet.can_spend():
                continue
            versions = sum(one.task_ids[0] == name for one in made)
            job = _main_job(base, int(task), by_job)
            sample, files, answer = draft_sample(
                adapter,
                f"{name}.v{versions + 1}",
                (code, base.tasks.titles[activity]),
                (name, base.tasks.statements[task]),
                (base.occupations[job], base.occupation_titles[job]),
                system.id,
            )
            wallet.pay(sum(cost(one, price) for one in answer.usage))
            if sample is None:
                failed += 1
                say(f"failed   {name}: {answer.problem}")
            else:
                archive.save(sample, files)
                say(f"drafted  {sample.id}")
    say(f"spent ${wallet.spent:.2f}. Next: python -m trials review --name <yours>")
    return failed


def _main_job(base: BaseYearData, task: int, hours: FloatArray) -> int:
    work = base.tasks.weights
    here = work.rows == task
    return int(work.cols[here][np.argmax(work.values[here] * hours[work.cols[here]])])


def review(name: str) -> int:
    page = Review(Archive(ARCHIVE), name)
    server, address = serve(page.show, page.save, PORT)
    say(f"Open {address} and press Ctrl+C here when you are finished.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


def baseline(sample: str, job: str, minutes: float, folder: Path) -> int:
    """Record a person's own answer to a sample."""
    archive = Archive(ARCHIVE)
    if sample not in {one.id for one in archive.samples("approved")}:
        raise ValueError(f"{sample} isn't an approved sample")
    files = {path.name: path.read_bytes() for path in sorted(folder.iterdir()) if path.is_file()}
    number = sum(one.sample_id == sample for one in archive.baselines()) + 1
    record = HumanBaseline(
        id=f"{sample}.person{number}", sample_id=sample, worker_occupation=job,
        minutes=minutes, output_files=tuple(files),
    )  # fmt: skip
    archive.save(record, files)
    return 0


def attempts(dollars: float) -> int:
    """Have every system do every approved sample once."""
    archive, wallet, params = Archive(ARCHIVE), Wallet(dollars), _params()
    limits = Limits(params["trials.time_limit"] * 60, params["trials.cost_limit"])
    done, left = {one.id for one in archive.attempts()}, 0
    for system in read_systems():
        adapter, price = connect(system), price_on(read_prices(), system.version, date.today())
        for sample in archive.samples("approved"):
            name = f"{sample.id}.{system.id}"
            if name in done:
                continue
            if not wallet.can_spend(limits.dollars):
                left += 1
                continue
            with DockerSandbox(archive.files("samples", sample.id)) as box:
                attempt, files = run_attempt(
                    name, sample, system, adapter, box, price, limits, date.today()
                )
            wallet.pay(attempt.cost_usd)
            archive.save(attempt, files)
            say(f"{attempt.end_reason:10} {name}  ${attempt.cost_usd:.2f}")
    say(f"spent ${wallet.spent:.2f}, {left} attempts left for another time")
    return left


def _queue(archive: Archive) -> tuple[Queue, set[str], set[str]]:
    """The same queue every time for the same attempts. Also who grades what."""
    samples, done = archive.samples("approved"), archive.attempts()
    rng = np.random.default_rng(SEED)
    queue = build_queue(samples, done, archive.baselines(), archive.contents(), read_systems(), rng)
    once, twice = people_grade(done, {one.id: one.activity_id for one in samples}, rng)
    return queue, once, twice


def grade_app(name: str, second: bool) -> int:
    archive = Archive(ARCHIVE)
    queue, once, twice = _queue(archive)
    page = Grading(archive, queue, name, twice if second else once)
    server, address = serve(page.show, page.save, PORT)
    say(f"Open {address} and press Ctrl+C here when you are finished.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


def grade_all(dollars: float) -> int:
    """One AI grade for every output."""
    archive, wallet = Archive(ARCHIVE), Wallet(dollars)
    queue, _, _ = _queue(archive)
    systems = {one.id: one for one in read_systems()}
    names = _settings()["graders"]
    graders = [systems[str(one)] for one in names] if isinstance(names, list) else []
    made_by = {one.id: systems[one.system_id] for one in archive.attempts()}
    graded = {one.target_id for one in archive.grades() if one.grader_kind == "llm"}
    items, failed, left = {item.id: item for item in queue.items}, 0, 0
    for place in still_to_grade(queue, [], "", "llm", None):
        target, item = queue.targets[place], items[place]
        if target in graded:
            continue
        if not wallet.can_spend():
            left += 1
            continue
        grader = pick_grader(made_by.get(target), graders)
        given = archive.texts("samples", item.sample_id)
        found, answer = grade(connect(grader), grader.id, item, given, target)
        price = price_on(read_prices(), grader.version, date.today())
        wallet.pay(sum(cost(one, price) for one in answer.usage))
        if found is None:
            failed += 1
            say(f"failed   {place}: {answer.problem}")
        else:
            archive.add_grade(found)
    say(f"spent ${wallet.spent:.2f}, {failed} failed, {left} left for another time")
    return failed + left


def results(dollars: float) -> int:
    """Measure, reason about what wasn't tested, check and write the numbers for the model."""
    base, archive, params = load_base(BASE), Archive(ARCHIVE), _params()
    systems, codes = read_systems(), base.tasks.activities
    if lacking := missing_systems(systems):
        say(f"not ready: trials/systems.yaml needs {' and '.join(lacking)}")
        return 1
    samples, done, grades = archive.samples("approved"), archive.attempts(), archive.grades()
    group = {one.id: ".".join(one.activity_id.split(".")[:3]) for one in samples}
    sample_of = {one.id: one.sample_id for one in done}
    sample_of |= {one.id: one.sample_id for one in archive.baselines()}
    agreed = agreement(grades, {made: group[sample] for made, sample in sample_of.items()})
    trusted = {one.group: one.trusted for one in agreed}
    trust = {one.activity_id: trusted.get(group[one.id], False) for one in samples}
    graded = collect(
        codes, [one.id for one in systems], samples, archive.baselines(), done, grades, trust
    )
    hours, physical = _work(base)
    measured = measure(graded, hours, len(systems), SEED)
    reasoned, near = _reason_all(base, measured.saving, physical, Wallet(dollars))
    saving, status, price = join(measured, reasoned, physical, near)
    laws, jobs = read_laws(ROOT / "rules"), base.labour.emp_state.sum(axis=1)
    discount = limit_discount(
        base.tasks,
        load(TIDY)["work_context"],
        base.occupations,
        licensed_share(laws, base.states, base.occupations, jobs),
        read_rules(),
        params,
    )
    exposure = exposure_arrays(base, discount, saving, status, price)
    check_anchors(read_anchors(), base.occupations, base.occupation_titles, exposure.H[:, 1])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "exposure.npz").write_bytes(pack(exposure))
    summary = {
        "level_system": systems[measured.system].id,
        "agreement": [vars(one) for one in agreed],
        "to_review": to_review(grades, frozenset(one.id for one in archive.baselines())),
        "tested": int((status == 0).sum()),
        "reasoned": int((status == 1).sum()),
        "physical": int((status == 2).sum()),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    say(json.dumps(summary, indent=2))
    return 0


def _reason_all(
    base: BaseYearData, saving: FloatArray, physical: BoolArray, wallet: Wallet
) -> tuple[dict[int, FloatArray], dict[int, IntArray]]:
    """Estimates for every untested activity that isn't physical. Earlier ones are kept."""
    system = _system(_settings()["reason"])
    price = price_on(read_prices(), system.version, date.today())
    path = RESULTS / "reasoned.json"
    kept = json.loads(path.read_text()) if path.exists() else {}
    tested = np.flatnonzero(~np.isnan(saving[:, 1]))
    codes, found, near = base.tasks.activities, {}, {}
    RESULTS.mkdir(parents=True, exist_ok=True)
    adapter = None
    for activity in np.flatnonzero(~physical & np.isnan(saving[:, 1])).tolist():
        near[activity] = siblings(activity, codes, tested)
        if codes[activity] not in kept:
            if not wallet.can_spend():
                raise RuntimeError(f"the limit was reached after {len(kept)} reasoned estimates")
            adapter = adapter or connect(system)
            tasks = [
                base.tasks.statements[i]
                for i in np.flatnonzero(base.tasks.activity == activity)[:SAMPLES]
            ]
            facts = facts_for(activity, base.tasks.titles, tasks, near[activity], saving)
            estimate, answer = reason_saving(adapter, facts, near[activity], saving)
            wallet.pay(sum(cost(one, price) for one in answer.usage))
            if estimate is None or answer.value is None:
                raise RuntimeError(f"{codes[activity]} needs a person to look: {answer.problem}")
            reasoning = answer.value.reasoning
            kept[codes[activity]] = {"range": estimate.tolist(), "reasoning": reasoning}
            path.write_text(json.dumps(kept, indent=2) + "\n")
        found[activity] = np.array(kept[codes[activity]]["range"])
    return found, near


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m trials", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)

    def step(command: str, text: str, /, **options: type) -> None:
        found = steps.add_parser(command, help=text)
        for option, kind in options.items():
            found.add_argument(f"--{option.replace('_', '-')}", type=kind, required=True)

    step("plan", "list the activities to test first", activities=int)
    step("draft", "draft work samples", activities=int, max_dollars=float)
    step("review", "approve or reject drafts in your browser", name=str)
    step("baseline", "record a person's answer", sample=str, job=str, minutes=float, folder=Path)
    step("run", "have every system do every approved sample", max_dollars=float)
    step("grade", "grade every output with an AI", max_dollars=float)
    step("grade-app", "grade outputs yourself in your browser", name=str)
    step("second-grade-app", "give a second opinion in your browser", name=str)
    step("results", "measure and write the numbers the model reads", max_dollars=float)
    given = parser.parse_args(arguments)
    match given.step:
        case "plan":
            left = plan(given.activities)
        case "draft":
            left = draft(given.activities, given.max_dollars)
        case "review":
            left = review(given.name)
        case "baseline":
            left = baseline(given.sample, given.job, given.minutes, given.folder)
        case "run":
            left = attempts(given.max_dollars)
        case "grade":
            left = grade_all(given.max_dollars)
        case "grade-app" | "second-grade-app":
            left = grade_app(given.name, given.step == "second-grade-app")
        case _:
            left = results(given.max_dollars)
    return int(left > 0)


if __name__ == "__main__":
    sys.exit(main())
