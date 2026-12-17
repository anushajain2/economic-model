"""What each category of consumer spending buys, before and after transport and shops' margins."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import QUARTERS_PER_YEAR

from pipeline.crosswalks.spending import broad_lines
from pipeline.parse.reading import Columns, LayoutError, numbers, one_member, pick
from pipeline.sources import BASE_YEAR

MILLION = 1e6
_PARTS: Columns = {
    "producers": ("Producers' Value", "Producers Value"),
    "transport": ("Transportation", "Transportation Costs"),
    "wholesale": "Wholesale",
    "retail": "Retail",
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    book = pd.ExcelFile(one_member(folder, "PCEBridge*.xlsx"))
    sheet = str(BASE_YEAR)
    if sheet not in book.sheet_names:
        raise LayoutError(f"the spending bridge has no sheet called {sheet}")
    raw = pd.read_excel(book, sheet, header=None, dtype=object)
    heads = (
        raw.map(lambda cell: str(cell).strip().lower() == "commodity code").any(axis=1).to_numpy()
    )
    if not heads.any():
        raise LayoutError("the spending bridge has no column Commodity Code")
    top = int(heads.argmax())
    table = raw.iloc[top + 1 :].copy()
    heading = raw.iloc[top]
    if top > 0:  # some headings stand one row higher
        heading = heading.where(heading.notna(), raw.iloc[top - 1])
    table.columns = pd.Index([str(cell).replace("\n", " ").strip() for cell in heading])
    names: Columns = {"category": ("PCE Category", "NIPA Category"), "commodity": "Commodity Code"}
    found = pick(table, {**names, **_PARTS}, "the spending bridge").dropna(subset=["commodity"])
    found["category"] = broad_lines(found["category"].astype(str).str.strip())
    found["commodity"] = found["commodity"].astype(str).str.strip()
    for part in _PARTS:
        found[part] = numbers(found[part]).fillna(0.0) * MILLION / QUARTERS_PER_YEAR
    return {"spending_bridge": found.groupby(["category", "commodity"], as_index=False).sum()}
