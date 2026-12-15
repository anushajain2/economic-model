"""A small made-up economy, to try the model and the website on before real data exists."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from ripple_engine.store import save_snapshot
from ripple_engine.types import Meta, Snapshot

from pipeline.registry import load_registry
from tests.fixtures.toy.snapshot import toy_snapshot

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "clerks": "Clerks (made up)",
    "crafts": "Crafts (made up)",
    "39": "Ohio",
    "06": "California",
}


def example(copies: int) -> Snapshot:
    """The toy economy with names people can read. It stays marked as made up.

    Nine in ten companies are ready for AI, in the middle of their range, not all of them.
    """
    plain = toy_snapshot(copies=copies)
    meta = plain.meta.model_dump()
    for group in (
        "industries",
        "occupations",
        "occupation_groups",
        "activities",
        "tasks",
        "states",
        "spending_categories",
    ):
        for item in meta[group]:
            item["label"] = NAMES.get(
                item["code"].lower(), item["code"].replace("_", " ").capitalize()
            )
    ready = np.full_like(plain.exposure.kappa, 0.9)
    exposure = replace(plain.exposure, kappa=ready)
    return replace(plain, meta=Meta.model_validate(meta), exposure=exposure)


def save_example(folder: Path, copies: int) -> None:
    save_snapshot(example(copies), folder)
    registry = load_registry(ROOT / "params" / "registry.yaml")
    (folder / "registry.json").write_text(registry.model_dump_json(indent=1) + "\n")
