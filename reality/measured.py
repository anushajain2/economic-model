"""What happened, worked out from raw data."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from ripple_engine.conventions import CUSHION_BANDS, MONTHS_PER_QUARTER, FloatArray

from behaviour.moments import MARGIN, read_homes
from pipeline.crosswalks.industries import naics_to_bea
from pipeline.parse.reading import open_members, read_csv

Month = tuple[int, int]  # year and month
Quarter = tuple[int, int]  # year and quarter


class MissingDataError(ValueError):
    """The tables don't cover what a comparison needs."""


def quarter_average(prices: pd.DataFrame, series: str, quarter: Quarter) -> float:
    """Average of a monthly series over the three months of a quarter."""
    year, which = quarter
    last = which * MONTHS_PER_QUARTER
    mine = prices[
        (prices["series"] == series)
        & (prices["year"] == year)
        & prices["month"].between(last - MONTHS_PER_QUARTER + 1, last)
    ]
    if len(mine) != MONTHS_PER_QUARTER:
        raise MissingDataError(f"{series} doesn't cover {year} quarter {which}")
    return float(mine["value"].mean())


def rise(prices: pd.DataFrame, series: str, start: Quarter, end: Quarter) -> float:
    """end / start - 1, between quarterly averages."""
    return quarter_average(prices, series, end) / quarter_average(prices, series, start) - 1


def _month(table: pd.DataFrame, month: Month) -> pd.DataFrame:
    found = table[(table["year"] == month[0]) & (table["month"] == month[1])]
    if found.empty:
        raise MissingDataError(f"nothing for month {month[1]} of {month[0]}")
    return found


def spending_changes(
    spending: pd.DataFrame, accounts: Mapping[str, Sequence[str]], start: Month, end: Month
) -> FloatArray:
    """Change in real spending between two months as a share, by spending category, [K].

    accounts: the national accounts' names for what each category covers.
    """
    before, after = (
        _month(spending, month).set_index("account")["value"] for month in (start, end)
    )
    wanted = {name for names in accounts.values() for name in names}
    if missing := sorted(wanted - set(before.index) | wanted - set(after.index)):
        raise MissingDataError(f"no monthly spending on {', '.join(missing)}")
    return np.array(
        [after[list(names)].sum() / before[list(names)].sum() - 1 for names in accounts.values()]
    )


def jobs_by_industry(jobs: pd.DataFrame, month: Month, industries: Sequence[str]) -> FloatArray:
    """Jobs in a month by industry, NaN where the survey doesn't separate an industry, [I].

    The survey lists industries inside larger ones, so a code counts only if no shorter code
    that starts it belongs to the same industry.
    """
    table = naics_to_bea(_month(jobs, month))
    table = table[table["bea"] != ""]
    owner = dict(zip(table["industry"], table["bea"], strict=True))
    inside = [
        any(owner.get(code[:length]) == industry for length in range(2, len(code)))
        for code, industry in owner.items()
    ]
    total = table[~np.array(inside, dtype=bool)].groupby("bea")["jobs"].sum()
    found: FloatArray = total.reindex(list(industries)).to_numpy(dtype=np.float64)
    return found


# --- payments to households: the interview survey ---

PAYMENT = 800  # the survey's code for a 2020 payment


def read_payments(folder: Path) -> pd.DataFrame:
    """One row per household and interview: spending, savings and the payment reported."""
    about = pd.concat(
        [
            read_csv(file, {"record": "NEWID", "month": "QINTRVMO"}, name, text=("record",))
            for name, file in open_members(folder, "fmli*.csv").items()
        ],
        ignore_index=True,
    )
    received = read_csv(
        next(iter(open_members(folder, "cnt20*.csv").values())),
        {"record": "NEWID", "code": "CONTCODE", "amount": "CONTEXPX"},
        "payments in 2020",
        text=("record",),
    )
    paid = received[pd.to_numeric(received["code"], errors="coerce") == PAYMENT]
    # The two files may not write the same number of leading zeros.
    amount = paid.groupby(paid["record"].str.strip().str.lstrip("0"))["amount"].sum()
    record = about["record"].str.strip()
    about = pd.DataFrame(
        {
            "home": record.str[:-1],
            "interview": record.str[-1].astype(int),
            "month": about["month"].astype(int),
            "payment": record.str.lstrip("0").map(amount).fillna(0.0),
        }
    ).drop_duplicates(["home", "interview"])
    return read_homes(folder).merge(about, on=["home", "interview"])


# Interviews that asked about the payments, and each looks back over three months.
ASKED = (6, 7, 8, 9)
FEWEST = 100  # households behind an estimate worth using


def _spent(change: FloatArray, payment: FloatArray, month: FloatArray, weight: FloatArray) -> float:
    """Weighted least squares of the change in spending on the payment, by month of interview."""
    inside = (month[:, None] == np.unique(month)).astype(float)
    root = np.sqrt(weight)
    columns = np.column_stack([payment, inside]) * root[:, None]
    return float(np.linalg.lstsq(columns, change * root, rcond=None)[0][0])


def spent_of_payment(homes: pd.DataFrame, seed: int, draws: int = 500) -> FloatArray:
    """Share of a payment spent within the quarter, [3, 1 + cushions]: estimate, low and high.

    The first column covers everyone and the rest are by months of fixed costs that savings
    cover. Each household's change in spending since its last interview is compared with the
    payment it got, among households interviewed in the same month, so what happened to everyone
    cancels out. The range comes from redrawing households.
    """
    homes = homes.sort_values(["home", "interview"])
    group = homes.groupby("home")
    total = homes["flexible"] + homes["fixed"]
    homes = homes.assign(
        change=total.groupby(homes["home"]).diff(),
        step=group["interview"].diff(),
        savings=group["savings"].transform("max"),
        usual=group["fixed"].transform("first"),
    )
    seen = homes[(homes["step"] == 1) & homes["month"].isin(ASKED)]
    monthly = seen["usual"] / MONTHS_PER_QUARTER
    months = np.where(monthly > 0, seen["savings"] / monthly.where(monthly > 0, 1.0), np.inf)
    known = seen["savings"].notna().to_numpy()
    band = np.where(known, np.searchsorted(CUSHION_BANDS, months, side="right"), -1)
    columns = [seen[name].to_numpy(float) for name in ("change", "payment", "month", "weight")]
    rng = np.random.default_rng(seed)
    result = np.full((3, len(CUSHION_BANDS) + 2), np.nan)
    for place in range(result.shape[1]):
        rows = np.arange(len(seen)) if place == 0 else np.flatnonzero(band == place - 1)
        mine = [values[rows] for values in columns]
        if rows.size < FEWEST or np.ptp(mine[1]) == 0:
            continue
        estimate = _spent(*mine)
        again = []
        for _ in range(draws):
            drawn = rng.integers(0, rows.size, rows.size)
            again.append(_spent(*(values[drawn] for values in mine)))
        margin = MARGIN * float(np.std(again))
        result[:, place] = estimate, estimate - margin, estimate + margin
    return result
