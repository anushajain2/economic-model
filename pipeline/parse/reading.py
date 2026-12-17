"""Open raw files and pick out columns, with clear errors when a layout isn't as expected."""

import fnmatch
import io
import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

# A tidy column and the names it goes by in different editions of the raw file.
Columns = Mapping[str, str | tuple[str, ...]]

SUPPRESSED = ("*", "**", "#", "(D)", "(NA)", "(X)", "D", "S", "N", "X", "...", "---", "-", "")


class LayoutError(ValueError):
    """A raw file doesn't have the parts the parser needs."""


def open_members(folder: Path, pattern: str) -> dict[str, IO[bytes]]:
    """Files whose own name matches a pattern, in a folder or inside its archives."""
    found: dict[str, IO[bytes]] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for name in sorted(archive.namelist()):
                    if fnmatch.fnmatch(name.rsplit("/", 1)[-1].lower(), pattern.lower()):
                        found[name] = io.BytesIO(archive.read(name))
        elif fnmatch.fnmatch(path.name.lower(), pattern.lower()):
            found[path.name] = io.BytesIO(path.read_bytes())
    if not found:
        raise LayoutError(f"nothing in {folder} is called {pattern}")
    return found


def has_member(folder: Path, pattern: str) -> bool:
    try:
        return bool(open_members(folder, pattern))
    except LayoutError:
        return False


def one_member(folder: Path, pattern: str) -> IO[bytes]:
    found = open_members(folder, pattern)
    if len(found) > 1:
        raise LayoutError(f"{pattern} matches {len(found)} files in {folder}: {sorted(found)[:5]}")
    return next(iter(found.values()))


def _options(names: str | tuple[str, ...]) -> tuple[str, ...]:
    return (names,) if isinstance(names, str) else names


def pick(table: pd.DataFrame, columns: Columns, where: str) -> pd.DataFrame:
    """The wanted columns under their tidy names. Capitals don't matter."""
    present = {str(name).strip().lower(): name for name in table.columns}
    chosen, missing = {}, []
    for tidy, names in columns.items():
        options = _options(names)
        match = next((present[name.lower()] for name in options if name.lower() in present), None)
        if match is None:
            missing.append(" or ".join(options))
        else:
            chosen[tidy] = table[match]
    if missing:
        raise LayoutError(f"{where} has no column {', '.join(missing)}")
    return pd.DataFrame(chosen)


def read_csv(
    file: IO[bytes], columns: Columns, where: str, separator: str = ",", text: Sequence[str] = ()
) -> pd.DataFrame:
    """Wanted columns of a delimited file. text: tidy columns to keep exactly as written."""
    wanted = {name.lower() for names in columns.values() for name in _options(names)}
    as_text = {name.lower() for tidy in text for name in _options(columns[tidy])}
    header = file.readline().decode("utf-8-sig").rstrip("\r\n").split(separator)
    names = [name.strip().strip('"') for name in header]
    use = [i for i, name in enumerate(names) if name.lower() in wanted]
    table = pd.read_csv(
        file,
        sep=separator,
        header=None,
        names=names,
        usecols=use,
        dtype={names[i]: str for i in use if names[i].lower() in as_text},
        encoding="latin-1",
        low_memory=False,
    )
    return pick(table, columns, where)


def _as_text(values: pd.Series) -> pd.Series:
    text = values.astype(object).where(values.notna(), "").astype(str).str.strip()
    return text.where(~text.isin(["nan", "None", "<NA>"]), "")


def numbers(values: pd.Series) -> pd.Series:
    """Numbers, with an explicit gap where the publisher withheld or lacked a value."""
    text = _as_text(values).str.replace(",", "")
    found = pd.to_numeric(text, errors="coerce").astype("float64")
    strange = text[found.isna() & ~text.isin(SUPPRESSED)]
    if len(strange):
        raise LayoutError(f"{strange.iloc[0]!r} isn't a number")
    return found


def why_missing(values: pd.Series) -> pd.Series:
    """Why each value is missing, as the publisher marked it, or empty."""
    text = _as_text(values)
    return text.where(text != "", "blank").where(numbers(values).isna(), "")


# Industry and product codes. The two products in words are scrap, and goods not made here.
CODE = r"[A-Z0-9]{2,7}|Used|Other"


def coded_sheet(file: IO[bytes], sheet: str, known_column: str) -> pd.DataFrame:
    """A sheet whose rows start with a code and whose columns are headed by codes.

    known_column: a code that must head one of the columns, which is how the header is found.
    """
    book = pd.ExcelFile(file)
    if sheet not in book.sheet_names:
        names = ", ".join(map(str, book.sheet_names))
        raise LayoutError(f"no sheet called {sheet}: there are {names}")
    raw = pd.read_excel(book, sheet, header=None, dtype=object)
    cells = raw.map(lambda value: "" if pd.isna(value) else str(value).strip())
    heads = np.flatnonzero((cells.iloc[:, 1:] == known_column).any(axis=1).to_numpy())
    if not heads.size:
        raise LayoutError(f"sheet {sheet} has no column headed {known_column}")
    top = int(heads[-1])
    table = raw.iloc[top + 1 :].copy()
    table.columns = pd.Index(cells.iloc[top].tolist())
    codes = cells.iloc[top + 1 :, 0]
    table.index = pd.Index(codes)
    keep = [name for name in table.columns if re.fullmatch(CODE, name)]
    table = table.loc[codes.str.fullmatch(CODE).to_numpy(), keep]
    if table.index.has_duplicates or table.columns.has_duplicates:
        raise LayoutError(f"sheet {sheet} repeats a code")
    return table.apply(numbers)


def drop_columns(table: pd.DataFrame, words: Sequence[str], base_year: int) -> pd.DataFrame:
    """Remove columns that hold any of these words, or a year after the base year."""

    def unwanted(name: str) -> bool:
        years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", name)]
        return any(word in name.lower() for word in words) or any(y > base_year for y in years)

    return table.loc[:, [not unwanted(str(name)) for name in table.columns]]


def read_series(file: IO[bytes], where: str) -> pd.DataFrame:
    """A statistics office's plain list of series: id, year, month and value.

    Month 13 is the yearly average.
    """
    table = read_csv(
        file,
        {"series": "series_id", "year": "year", "period": "period", "value": "value"},
        where,
        separator="\t",
        text=("series", "period", "value"),
    )
    table = table[table["period"].str.fullmatch(r"M\d{2}")]
    found = pd.DataFrame(
        {
            "series": table["series"].str.strip(),
            "year": table["year"].astype("int64"),
            "month": table["period"].str.slice(1).astype("int64"),
            "value": numbers(table["value"]),
        }
    )
    return found.dropna()
