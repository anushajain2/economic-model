"""Bank tellers by year. Used only to check the model against past events."""

import re
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd

from pipeline.parse.reading import LayoutError, numbers, pick

_TITLE = "tellers"
_HEADS = ("occ_title", "occ_titl")  # older files cut names short
CENTURY_TURNS = 50  # two-digit years from here on belong to the last century


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """One archive a year, each with a national sheet that lists every occupation."""
    rows = []
    for path in sorted(folder.glob("oes*nat.zip")):
        found = re.search(r"(\d{2})nat$", path.stem)
        if found is None:
            raise LayoutError(f"{path.name} doesn't say which year it is")
        short = int(found.group(1))
        year = short + (1900 if short >= CENTURY_TURNS else 2000)
        rows.append({"year": year, "tellers": _tellers(path)})
    if not rows:
        raise LayoutError(f"no yearly files in {folder}")
    return {"bank_tellers": pd.DataFrame(rows)}


def _tellers(path: Path) -> float:
    with zipfile.ZipFile(path) as archive:
        sheets = [name for name in archive.namelist() if re.search(r"nat.*\.xlsx?$", name.lower())]
        for name in sorted(sheets):
            raw = pd.read_excel(BytesIO(archive.read(name)), header=None, dtype=object)
            cells = raw.map(lambda cell: str(cell).strip().lower())
            heads = cells.index[cells.isin(_HEADS).any(axis=1)]
            if not len(heads):
                continue
            table = raw.loc[heads[0] + 1 :]
            table.columns = pd.Index(cells.loc[heads[0]])
            wanted = pick(table, {"title": _HEADS, "jobs": "tot_emp"}, name)
            mine = wanted[wanted["title"].astype(str).str.strip().str.lower() == _TITLE]
            if len(mine):
                return float(numbers(mine["jobs"]).iloc[0])
    raise LayoutError(f"{path.name} has no count of tellers")
