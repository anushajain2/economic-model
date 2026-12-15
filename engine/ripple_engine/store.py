"""Save a snapshot as one folder and load it again, on a server or in the browser.

Each group of arrays is a compressed NumPy file, next to `meta.json`. A sparse matrix is kept
as its rows, columns and values. The metadata lists a checksum for every file.
"""

import hashlib
import io
from collections.abc import Callable, Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from ripple_engine.types import (
    ArrayBundle,
    ContractError,
    Kind,
    Meta,
    Snapshot,
    SparseMatrix,
    array_specs,
)

META = "meta.json"
# Shares of spending take the most room. Single precision is plenty for them, but rows must add
# up to 1 exactly, so they are rescaled on loading.
_SMALL_SHARES = "hh_budget_shares"


def bundle_types() -> dict[str, type[ArrayBundle]]:
    """The snapshot's groups of arrays, by field name."""
    return {item.name: item.type for item in fields(Snapshot) if item.name != "meta"}  # type: ignore[misc]


def pack(bundle: ArrayBundle) -> bytes:
    """A group of arrays as a compressed file. The same arrays always give the same bytes."""
    arrays: dict[str, Any] = {}
    for name, spec in array_specs(type(bundle)).items():
        value = getattr(bundle, name)
        if spec.kind is Kind.SPARSE:
            arrays |= {
                f"{name}.rows": value.rows,
                f"{name}.cols": value.cols,
                f"{name}.values": value.values,
                f"{name}.shape": np.array(value.shape),
            }
        else:
            arrays[name] = value.astype(np.float32) if name == _SMALL_SHARES else value
    file = io.BytesIO()
    np.savez_compressed(file, **arrays)
    return file.getvalue()


def unpack[B: ArrayBundle](bundle: type[B], content: bytes) -> B:
    """The arrays in a file written by `pack`."""
    values: dict[str, Any] = {}
    with np.load(io.BytesIO(content), allow_pickle=False) as stored:
        for name, spec in array_specs(bundle).items():
            if spec.kind is Kind.SPARSE:
                rows, cols, entries = (
                    stored[f"{name}.{part}"] for part in ("rows", "cols", "values")
                )
                n_rows, n_cols = stored[f"{name}.shape"].tolist()
                values[name] = SparseMatrix(rows, cols, entries, (n_rows, n_cols))
            elif name == _SMALL_SHARES:
                shares = stored[name].astype(np.float64)
                values[name] = shares / shares.sum(axis=1, keepdims=True)
            else:
                values[name] = stored[name]
    return bundle(**values)


def snapshot_files(snapshot: Snapshot) -> dict[str, bytes]:
    """Every file of a saved snapshot, by name."""
    files = {f"{name}.npz": pack(getattr(snapshot, name)) for name in bundle_types()}
    sums = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    meta = snapshot.meta.model_copy(update={"files": sums})
    return files | {META: (meta.model_dump_json(indent=1) + "\n").encode()}


def save_snapshot(snapshot: Snapshot, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in snapshot_files(snapshot).items():
        (folder / name).write_bytes(content)


def read_snapshot(read: Callable[[str], bytes]) -> Snapshot:
    """Build a snapshot from its files. Raises if any file isn't the one the metadata lists."""
    meta = Meta.model_validate_json(read(META))
    groups: Mapping[str, type[ArrayBundle]] = bundle_types()
    loaded: dict[str, Any] = {}
    for name, bundle in groups.items():
        file = f"{name}.npz"
        content = read(file)
        if hashlib.sha256(content).hexdigest() != meta.files.get(file):
            raise ContractError(f"{file} isn't the file this snapshot was published with")
        loaded[name] = unpack(bundle, content)
    return Snapshot(meta=meta, **loaded)


def load_snapshot(folder: Path) -> Snapshot:
    return read_snapshot(lambda name: (folder / name).read_bytes())
