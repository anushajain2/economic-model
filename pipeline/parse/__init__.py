"""Read each raw file into a tidy table: fixed column names, shared units, no silent gaps."""

import importlib
import pkgutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from pipeline.schemas import check_table

Tables = dict[str, pd.DataFrame]


def parsers() -> dict[str, Callable[[Path], Tables]]:
    """The parser of every source that the model or its checks read, by source id."""
    names = [module.name for module in pkgutil.iter_modules(__path__) if module.name != "reading"]
    return {name: importlib.import_module(f"{__name__}.{name}").parse for name in sorted(names)}


def parse_source(source_id: str, folder: Path) -> Tables:
    """Parse one source's folder and check every table against its schema."""
    tables = parsers()[source_id](folder)
    return {name: check_table(name, table) for name, table in tables.items()}


def save(tables: Tables, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)


def load(folder: Path) -> Tables:
    """Every tidy table saved in a folder."""
    return {path.stem: pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))}
