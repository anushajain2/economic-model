"""Read the parameter registry from disk. The engine only ever sees the validated result."""

from pathlib import Path

import yaml
from ripple_engine.types import Registry


def load_registry(path: Path) -> Registry:
    """Read and validate a registry file."""
    rows = yaml.safe_load(path.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a list of parameters")
    return Registry.model_validate(rows)


def missing_reasoning_files(registry: Registry, root: Path) -> list[str]:
    """Reasoning files that parameters point to but that don't exist under `root`."""
    references = {entry.reference for entry in registry.root if entry.basis == "reasoning"}
    return sorted(reference for reference in references if not (root / reference).is_file())
