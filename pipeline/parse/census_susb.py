"""Jobs by industry and company size."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import LayoutError, numbers, one_member, pick

# Company size in employees, from the numbered size classes of the published table. Some editions
# give companies of 500 and more as one class, others as several beside a class of all smaller ones.
SIZES = {
    "small": r"<20 employees",
    "large": r"\b500\+ employees",
    "up to 499": r"<500 employees",
    "all": r"total",
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    raw = pd.read_excel(one_member(folder, "us_state_naics_*.xlsx"), header=None, dtype=object)
    heads = raw.map(lambda cell: "naics" == str(cell).strip().lower()[:5]).any(axis=1).to_numpy()
    if not heads.any():
        raise LayoutError("the company size table has no column NAICS")
    top = int(heads.argmax())
    table = raw.iloc[top + 1 :].copy()
    table.columns = pd.Index([str(cell).replace("\n", " ").strip() for cell in raw.iloc[top]])
    return {"company_sizes": jobs_by_size(table)}


def jobs_by_size(raw: pd.DataFrame) -> pd.DataFrame:
    """National rows, with everyone between 20 and 499 employees as "medium"."""
    table = pick(
        raw,
        {
            "state": ("State", "State FIPS"),
            "industry": ("NAICS", "NAICS Code"),
            "size": ("Enterprise Size", "Enterprise Employment Size"),
            "jobs": "Employment",
        },
        "the company size table",
    )
    table = table[table["state"].astype(str).str.zfill(2) == "00"]
    size = table["size"].astype(str).str.lower()
    found = pd.DataFrame(
        {
            name: numbers(table["jobs"])[size.str.contains(pattern)].set_axis(
                table["industry"].astype(str).str.strip()[size.str.contains(pattern)]
            )
            for name, pattern in SIZES.items()
        }
    )
    found = found.dropna(subset="all")
    found["large"] = found["large"].fillna(found["all"] - found["up to 499"].fillna(0.0))
    found["small"] = found["small"].fillna(0.0)
    found["medium"] = (found["all"] - found["small"] - found["large"]).clip(lower=0)
    long = found[["small", "medium", "large"]].rename_axis("industry").reset_index()
    return long.melt("industry", var_name="size", value_name="jobs")
