"""Write everything the website loads: the economy, the presets, labels, jobs and the engine.

The website is made of static files, so whatever a page shows is worked out here or by the
engine in the visitor's browser. Run `make web-data`.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ripple.release import TITLES
from ripple.scenarios import PRESETS, read_presets, read_scenario
from ripple_engine.conventions import (
    AI_COST_SCALE_LIMITS,
    BENEFIT_SCALE_LIMITS,
    BROWSER_HOUSEHOLDS,
    BROWSER_RUNS,
    ENGINE_VERSION,
    FEWEST_SIMILAR,
    FIXED_KEYS,
    HIGHEST_CORPORATE_TAX_RATE,
    MAX_HORIZON_QUARTERS,
    YEARS_TO_PEAK_LIMITS,
    ActivityStatus,
    Level,
)
from ripple_engine.decompose import CHANNEL_LABELS
from ripple_engine.scenario import to_url_token
from ripple_engine.store import load_snapshot
from ripple_engine.types import CodeLabel, Registry, Snapshot
from ripple_engine.uncertainty import DRIVER_LABELS

from trials.archive import Archive

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "public" / "data"
MOST_TASKS, MOST_MOVES = 5, 5

# What a household can be described by, in the order of the engine's own codes.
PROFILE = {
    "kind": [label for _, label in FIXED_KEYS["kind"]],
    "youngest_child": ["no children", "under 5", "5 to 12", "13 to 17"],
    "tenure": ["rents", "owns, with a mortgage", "owns, without a mortgage"],
    "income_fifth": [label for _, label in FIXED_KEYS["fifth"]],
    "cushion": ["under 1 month", "1 to 3 months", "3 to 6 months", "6 months or more"],
    "area": ["city", "suburb", "rural area"],
}


def codes(items: Sequence[CodeLabel]) -> list[dict[str, str]]:
    return [{"code": one.code, "label": one.label} for one in items]


def site(snapshot: Snapshot, registry: Registry, placeholder: bool, out: Path) -> dict[str, Any]:
    """Labels, limits and parameters that every page uses."""
    meta = snapshot.meta
    presets = []
    for one in read_presets():
        if not (out / "presets" / one.name).is_dir():
            continue
        scenario = read_scenario(PRESETS / f"{one.name}.yaml", meta)
        presets.append(
            one.model_dump(mode="json")
            | {
                "label": scenario.label,
                "token": to_url_token(scenario),
                "scenario": scenario.model_dump(mode="json"),
            }
        )
    return {
        "versions": meta.versions.model_dump() | {"engine": ENGINE_VERSION},
        "placeholder": placeholder,
        "baseYear": meta.base_year,
        "presets": presets,
        "keys": {
            "industry": codes(meta.industries),
            "occupation": codes(meta.occupations),
            "category": codes(meta.spending_categories),
            "state": codes(meta.states),
            "occupation_group": codes(meta.occupation_groups),
            "activity": codes(meta.activities),
        }
        | {
            key: [{"code": code, "label": label} for code, label in items]
            for key, items in FIXED_KEYS.items()
        },
        "profile": PROFILE,
        "causeLabels": dict(CHANNEL_LABELS),
        "driverLabels": dict(DRIVER_LABELS),
        "registry": registry.model_dump(mode="json"),
        "sources": [
            {"id": one.id, "title": one.title, "type": one.source_type, "release": one.release}
            for one in meta.sources
        ],
        "arrays": {
            name.lower(): {"sources": entry.source_ids, "placeholder": entry.placeholder}
            for name, entry in meta.arrays.items()
        },
        "limits": {
            "yearsToPeak": YEARS_TO_PEAK_LIMITS,
            "aiCostScale": AI_COST_SCALE_LIMITS,
            "benefitScale": BENEFIT_SCALE_LIMITS,
            "highestCorporateTax": HIGHEST_CORPORATE_TAX_RATE,
            "horizonQuarters": MAX_HORIZON_QUARTERS,
        },
        "runs": BROWSER_RUNS,
        "households": BROWSER_HOUSEHOLDS,
        "fewestSimilar": FEWEST_SIMILAR,
    }


def jobs(snapshot: Snapshot, titles: dict[str, list[str]]) -> list[dict[str, Any]]:
    """For each occupation: what AI could save, on which tasks, and where people move to."""
    meta, work, labour = snapshot.meta, snapshot.exposure, snapshot.labour
    weight, discount = work.task_weight, work.limit_discount
    limits = dict(
        zip(zip(discount.rows.tolist(), discount.cols.tolist(), strict=True),
            discount.values.tolist(), strict=True)
    )  # fmt: skip
    tasks: dict[int, list[dict[str, Any]]] = {}
    for task, occupation, share in zip(
        weight.rows.tolist(), weight.cols.tolist(), weight.values.tolist(), strict=True
    ):
        activity = int(work.task_activity[task])
        saving = max(float(work.activity_saving[activity, Level.CENTRAL]), 0.0)
        tasks.setdefault(occupation, []).append(
            {
                "label": meta.tasks[task].label,
                "activity": meta.activities[activity].code,
                "share": share,
                "saving": saving * (1 - limits.get((task, occupation), 0.0)),
                "status": ActivityStatus(int(work.activity_status[activity])).name.lower(),
            }
        )
    employed = labour.emp.sum(axis=0)
    pay = (labour.emp * labour.wage).sum(axis=0) / np.maximum(employed, 1)
    moves = snapshot.transitions.transitions
    found = []
    for place, one in enumerate(meta.occupations):
        # Tasks that take more of the working week matter more.
        ranked = sorted(tasks.get(place, []), key=lambda task: -task["saving"] * task["share"])
        helped = [task for task in ranked if task["saving"] > 0][:MOST_TASKS]
        untouched = sorted(
            (task for task in ranked if task not in helped),
            key=lambda task: (task["saving"], -task["share"]),
        )[:MOST_TASKS]
        mine = np.flatnonzero((moves.rows == place) & (moves.cols != place) & (moves.values > 0))
        order = mine[np.argsort(-moves.values[mine], kind="stable")][:MOST_MOVES]
        total = float(moves.values[mine].sum())
        found.append(
            {
                "code": one.code,
                "label": one.label,
                "saving": work.H[place].tolist(),
                "jobs": float(employed[place]),
                "pay": float(pay[place]),
                "helped": helped,
                "untouched": untouched,
                "titles": titles.get(one.code, []),
                "moves": [
                    {
                        "to": meta.occupations[int(moves.cols[move])].code,
                        "share": float(moves.values[move]) / total,
                        "pay": float(pay[moves.cols[move]] / pay[place]) - 1,
                    }
                    for move in order
                ],
            }
        )
    return found


def trials(snapshot: Snapshot, archive: Archive) -> list[dict[str, Any]]:
    """Every work activity, how its saving is known, and the trials behind it."""
    work = snapshot.exposure
    samples, attempts, grades = archive.samples("approved"), archive.attempts(), archive.grades()
    by_target: dict[str, list[dict[str, Any]]] = {}
    for grade in grades:
        by_target.setdefault(grade.target_id, []).append(
            grade.model_dump(include={"grader_kind", "rating", "check_minutes", "fix_minutes"})
        )
    found = []
    for place, one in enumerate(snapshot.meta.activities):
        mine = [sample for sample in samples if sample.activity_id == one.code]
        found.append(
            {
                "code": one.code,
                "label": one.label,
                "status": ActivityStatus(int(work.activity_status[place])).name.lower(),
                "saving": work.activity_saving[place].tolist(),
                "samples": [
                    {
                        "id": sample.id,
                        "workOrder": sample.work_order,
                        "guide": sample.grading_guide,
                        "attempts": [
                            {
                                "system": made.system_version,
                                "output": made.transcript,
                                "grades": by_target.get(made.id, []),
                            }
                            for made in attempts
                            if made.sample_id == sample.id
                        ],
                    }
                    for sample in mine
                ],
            }
        )
    return found


def checks() -> dict[str, Any]:
    """Past events and the survey year kept aside. None: not run yet."""

    def read(path: Path) -> Any:  # noqa: ANN401 - JSON
        return json.loads(path.read_text()) if path.is_file() else None

    behaviour = read(ROOT / "data" / "interim" / "behaviour" / "report.json")
    return {
        "reality": read(ROOT / "reports" / "reality_checks.json"),
        "heldOut": behaviour and behaviour["held_out_year"],
    }


def reasoning() -> dict[str, str]:
    """Every written argument, by its path."""
    folder = ROOT / "docs" / "reasoning"
    return {str(one.relative_to(ROOT)): one.read_text() for one in sorted(folder.glob("*.md"))}


def wheel(out: Path) -> str:
    """Build the engine for the browser and return the file's name."""
    subprocess.run(
        ["uv", "build", "--wheel", "--package", "ripple-engine", "--out-dir", str(out)],
        check=True, cwd=ROOT, capture_output=True,
    )  # fmt: skip
    return next(out.glob("*.whl")).name


def write(data: Path, presets: Path, out: Path = OUT) -> None:
    """Replace the website's data with that of one economy and its presets."""
    snapshot = load_snapshot(data)
    registry = Registry.model_validate_json((data / "registry.json").read_text())
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(presets, out / "presets", ignore=shutil.ignore_patterns("index.json"))
    (out / "snapshot").mkdir()
    # Only the job search needs the everyday titles.
    titles = data / TITLES
    for path in sorted(one for one in data.iterdir() if one != titles):
        shutil.copy(path, out / "snapshot" / path.name)
    (out / "engine").mkdir()
    # Made-up parameters count too: nothing that rests on them is real.
    made_up = snapshot.meta.placeholder or any(one.placeholder for one in registry.root)
    content = {
        "site": site(snapshot, registry, made_up, out)
        | {
            "wheel": wheel(out / "engine"),
            "snapshot": sorted(one.name for one in (out / "snapshot").iterdir()),
        },
        "jobs": jobs(snapshot, json.loads(titles.read_text()) if titles.is_file() else {}),
        "trials": trials(snapshot, Archive(ROOT / "data" / "trials")),
        "checks": checks(),
        "reasoning": reasoning(),
        "graph": json.loads((ROOT / "schemas" / "graph.json").read_text()),
    }
    # Changes whenever any file does, so that returning visitors never mix old and new files.
    digest = hashlib.sha256()
    for path in sorted(one for one in out.rglob("*") if one.is_file()):
        digest.update(path.relative_to(out).as_posix().encode() + path.read_bytes())
    digest.update(json.dumps(content, sort_keys=True).encode())
    content["site"]["build"] = digest.hexdigest()[:12]
    for name, value in content.items():
        (out / f"{name}.json").write_text(json.dumps(value, allow_nan=False) + "\n")


def main(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.web_data", description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "example")
    parser.add_argument("--presets", type=Path, default=ROOT / "data" / "presets")
    chosen = parser.parse_args(arguments)
    write(chosen.data, chosen.presets)
    sys.stdout.write(f"wrote    {OUT.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
