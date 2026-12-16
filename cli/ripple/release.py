"""Put a release together, and refuse if anything in it isn't real or hasn't been checked."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ripple_engine.store import save_snapshot, unpack
from ripple_engine.types import ExposureArrays, PolicyArrays, Registry, SnapshotVersions

from behaviour.__main__ import RESULTS as BEHAVIOUR
from pipeline.__main__ import BASE, MANIFEST
from pipeline.manifest import EvidenceRuleError, Manifest, check_evidence_rule
from pipeline.registry import load_registry, missing_reasoning_files
from pipeline.release import assemble, load_base, source_records
from reality import EVENTS
from ripple import ROOT
from trials.__main__ import RESULTS as TRIALS
from trials.package import ReleaseError, check_anchors, read_anchors

REGISTRY = ROOT / "params" / "registry.yaml"
SNAPSHOT = ROOT / "data" / "snapshot"
REGISTRY_COPY = "registry.json"
TITLES = "titles.json"  # everyday job titles, for the search on the website


@dataclass(frozen=True)
class Parts:
    """Where the pieces of a release are."""

    base: Path = BASE
    exposure: Path = TRIALS / "exposure.npz"
    policies: Path = BEHAVIOUR / "policies.npz"
    behaviour_report: Path = BEHAVIOUR / "report.json"
    manifest: Path = MANIFEST
    reality: Path = ROOT / "reports" / "reality_checks.json"
    registry: Path = REGISTRY


def registry_problems(registry: Registry) -> list[str]:
    """Parameters that still need evidence. Every entry names a basis, or it wouldn't load."""
    problems = [
        f"{entry.id} is still a placeholder" for entry in registry.root if entry.placeholder
    ]
    return problems + [f"{name} is missing" for name in missing_reasoning_files(registry, ROOT)]


def anchor_problems(parts: Parts) -> list[str]:
    """Jobs whose measured saving is outside the band that plain reasoning gives."""
    if missing := _missing(parts.base, parts.exposure):
        return missing
    base, exposure = load_base(parts.base), unpack(ExposureArrays, parts.exposure.read_bytes())
    try:
        check_anchors(read_anchors(), base.occupations, base.occupation_titles, exposure.H[:, 1])
    except ReleaseError as error:
        return [str(error)]
    return []


def held_out_problems(parts: Parts) -> list[str]:
    """Whether behaviour matches the survey year that was kept aside."""
    if missing := _missing(parts.behaviour_report):
        return missing
    report: Any = json.loads(parts.behaviour_report.read_text())
    return [] if report["held_out_year"]["passed"] else ["behaviour misses the held-out year"]


def reality_problems(parts: Parts) -> list[str]:
    """Past events the model misses without a written explanation."""
    if missing := _missing(parts.reality):
        return missing
    checks: Any = json.loads(parts.reality.read_text())
    if not checks:
        return ["no reality check has been run"]
    run = {one["id"] for one in checks}
    return [
        f"{name} has not been compared with the model"
        for id_, name in EVENTS.items()
        if id_ not in run
    ] + [
        f"{one['name']} fails without an explanation"
        for one in checks
        if not one["passed"] and not one.get("explanation", "").strip()
    ]


def manifest_problems(parts: Parts) -> list[str]:
    if missing := _missing(parts.manifest):
        return missing
    try:
        check_evidence_rule(Manifest.model_validate_json(parts.manifest.read_text()))
    except EvidenceRuleError as error:
        return [str(error)]
    return []


def problems(parts: Parts) -> list[str]:
    """Everything that stands in the way of a release."""
    found = [
        *registry_problems(load_registry(parts.registry)),
        *manifest_problems(parts),
        *anchor_problems(parts),
        *held_out_problems(parts),
        *reality_problems(parts),
        *_missing(parts.policies),
    ]
    return list(dict.fromkeys(found))


def build(parts: Parts, versions: SnapshotVersions, out: Path) -> None:
    """Write the snapshot. Raises `ReleaseError` with the full list if anything is wrong."""
    if found := problems(parts):
        raise ReleaseError("not ready for release:\n" + "\n".join(f"- {one}" for one in found))
    manifest = Manifest.model_validate_json(parts.manifest.read_text())
    base = load_base(parts.base)
    snapshot = assemble(
        base,
        unpack(ExposureArrays, parts.exposure.read_bytes()),
        unpack(PolicyArrays, parts.policies.read_bytes()),
        versions,
        source_records(manifest, versions.trials, versions.behaviour),
    )
    save_snapshot(snapshot, out)
    (out / TITLES).write_text(json.dumps(base.job_titles) + "\n")
    (out / REGISTRY_COPY).write_text(load_registry(parts.registry).model_dump_json(indent=1) + "\n")


def _missing(*paths: Path) -> list[str]:
    return [
        f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} is missing"
        for path in paths
        if not path.exists()
    ]
