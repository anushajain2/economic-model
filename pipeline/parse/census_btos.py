"""Share of businesses in each sector that used AI in the base year."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import LayoutError, one_member, pick
from pipeline.sources import BASE_YEAR

PERCENT = 100
QUESTION = r"in the last two weeks.*use.*artificial intelligence"


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    book = pd.ExcelFile(one_member(folder, "Sector.xlsx"))
    answers = pd.read_excel(book, "Response Estimates", dtype=object)
    dates = pd.read_excel(book, "Collection and Reference Dates", dtype=object)
    return {"ai_use": share_using_ai(answers, dates)}


def share_using_ai(answers: pd.DataFrame, dates: pd.DataFrame) -> pd.DataFrame:
    """Average "yes" share over the survey rounds that fall in the base year."""
    rounds = pick(
        dates, {"round": "Smpdt", "start": ("Ref Start", "Reference Period Start")}, "survey dates"
    )
    started = pd.to_datetime(rounds["start"])
    wanted = {str(one) for one in rounds.loc[started.dt.year == BASE_YEAR, "round"]}
    names = pick(
        answers,
        {"sector": "Sector", "question": "Question", "answer": "Answer"},
        "the business survey",
    )
    columns = [name for name in answers.columns if str(name) in wanted]
    yes = names["question"].astype(str).str.lower().str.contains(QUESTION) & (
        names["answer"].astype(str).str.strip().str.lower() == "yes"
    )
    shares = answers.loc[yes, columns].apply(
        lambda column: pd.to_numeric(column.astype(str).str.rstrip("%"), errors="coerce")
    )
    found = pd.DataFrame(
        {
            "sector": names.loc[yes, "sector"].astype(str).str.strip(),
            "share": shares.mean(axis=1) / PERCENT,
        }
    )
    found = found.dropna()
    if found.empty:
        raise LayoutError(f"the business survey has no answers about AI from {BASE_YEAR}")
    return found
