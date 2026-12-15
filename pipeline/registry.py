"""Read the parameter registry from disk. The engine only ever sees the validated result."""

from pathlib import Path

import yaml
from ripple_engine.conventions import Level
from ripple_engine.types import Registry


def load_registry(path: Path) -> Registry:
    """Read and validate a registry file."""
    rows = yaml.safe_load(path.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a list of parameters")
    return Registry.model_validate(rows)


def values_at(registry: Registry, level: Level) -> dict[str, float]:
    """Every parameter's central value, or the low or high end of its range where it has one."""
    ends = {Level.LOW: 0, Level.HIGH: 1}
    return {
        entry.id: entry.value
        if entry.range is None or level is Level.CENTRAL
        else entry.range[ends[level]]
        for entry in registry.root
    }


def missing_reasoning_files(registry: Registry, root: Path) -> list[str]:
    """Reasoning files that parameters point to but that don't exist under `root`."""
    references = {entry.reference for entry in registry.root if entry.basis == "reasoning"}
    return sorted(reference for reference in references if not (root / reference).is_file())
