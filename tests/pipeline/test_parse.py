"""Every reader on a small invented file in the published layout."""

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ripple_engine.conventions import AreaType, HouseholdKind, Status, Tenure

from pipeline import parse, schemas
from pipeline.crosswalks.spending import accounts_names
from pipeline.parse import (
    bea_io_summary,
    bls_nem,
    bls_oews,
    census_acs_pums,
    census_btos,
    census_cps_basic,
    census_sipp,
    fed_scf,
    onet_db,
)
from pipeline.parse.bls_ce_pumd import LINES
from pipeline.parse.reading import (
    LayoutError,
    drop_columns,
    numbers,
    open_members,
    read_series,
    why_missing,
)
from pipeline.sources import load_sources


def even(rows: list[list[Any]]) -> pd.DataFrame:
    """Rows of different lengths as a table, with blanks at the end of short ones."""
    longest = max(len(row) for row in rows)
    return pd.DataFrame([[*row, *[None] * (longest - len(row))] for row in rows])


def write(folder: Path, name: str, rows: list[dict[str, Any]], sep: str = ",") -> None:
    pd.DataFrame(rows).to_csv(folder / name, index=False, sep=sep)


def test_every_reader_belongs_to_a_source_and_every_table_to_a_schema() -> None:
    assert set(parse.parsers()) <= {source.id for source in load_sources()}
    with pytest.raises(ValueError, match="tasks is empty"):
        schemas.check_table("tasks", pd.DataFrame())


# --- shared tools ---


def test_files_are_found_in_folders_and_archives(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "all.zip", "w") as archive:
        archive.writestr("inner/One.CSV", "a")
        archive.writestr("inner/two.txt", "b")
    (tmp_path / "three.csv").write_text("c")
    found = open_members(tmp_path, "*.csv")
    assert [file.read() for file in found.values()] == [b"a", b"c"]
    with pytest.raises(LayoutError, match=r"called \*\.dat"):
        open_members(tmp_path, "*.dat")


def test_withheld_values_are_gaps_with_a_reason() -> None:
    raw = pd.Series(["1,234", "*", None, " 5 ", "(D)"])
    assert numbers(raw).fillna(-1).tolist() == [1234, -1, -1, 5, -1]
    assert why_missing(raw).tolist() == ["", "*", "blank", "", "(D)"]
    with pytest.raises(LayoutError, match="'abc' isn't a number"):
        numbers(pd.Series(["abc"]))


def test_series_lists(tmp_path: Path) -> None:
    file = tmp_path / "s.txt"
    file.write_text(
        "series_id\tyear\tperiod\tvalue\tnotes\nA1  \t2023\tM01\t 1.5\t\nA1  \t2023\tQ01\t 9\t\n"
        "A1  \t2025\tM10\t -\t9\n"  # a month that was never collected
    )
    with file.open("rb") as opened:
        table = read_series(opened, "a list")
    assert table.to_numpy().tolist() == [["A1", 2023, 1, 1.5]]


# --- industry tables ---


def sheet(path: Path, columns: list[str], rows: dict[str, list[Any]]) -> None:
    """A published table: two title rows, codes above names, then rows with codes and names."""
    body = [["Title"], ["(Millions of dollars)"], ["", "", *columns], ["IOCode", "Name", *columns]]
    body += [[code, f"name of {code}", *values] for code, values in rows.items()]
    body += [["Note: invented"]]
    with pd.ExcelWriter(path) as book:
        pd.DataFrame([["wrong year"]]).to_excel(book, sheet_name="2022", index=False)
        even(body).to_excel(book, sheet_name="2023", header=False, index=False)


def test_make_use_and_import_tables(tmp_path: Path) -> None:
    sheet(
        tmp_path / "IOMake_Before_Redefinitions_1997-2023_Summary.xlsx",
        ["111CA", "22", "T007"],
        {"111CA": [4, "...", 4], "22": [1, 8, 9], "T007": [5, 8, 13]},
    )
    sheet(
        tmp_path / "IOUse_Before_Redefinitions_PRO_1997-2023_Summary.xlsx",
        ["111CA", "22", "T001", "F010", "T004"],
        {
            "111CA": [1, 1, 2, 3, 5],
            "22": [1, 2, 3, 5, 8],
            "T005": [2, 3, 5, 8, 13],
            "V001": [1, 3, 4, None, None],
            "V002": [0, 1, 1, None, None],
            "V003": [1, 2, 3, None, None],
            "T006": [2, 6, 8, None, None],
        },
    )
    sheet(
        tmp_path / "ImportMatrices_Before_Redefinitions_SUM_1997-2023.xlsx",
        ["111CA", "22", "F010"],
        {"111CA": [0, 1, 1], "22": [0, 0, 0]},
    )
    found = parse.parse_source("bea_io_summary", tmp_path)
    million = 1e6 / 4
    make = found["io_make"].set_index(["industry", "commodity"])["value"]
    assert make["22", "111CA"] == million
    assert make["111CA", "22"] == 0
    assert len(make) == 4
    use = found["io_use"].set_index(["commodity", "buyer"])["value"]
    assert set(use.index.get_level_values("buyer")) == {"111CA", "22", "F010"}
    assert use["22", "F010"] == 5 * million
    added = found["io_value_added"].set_index(["industry", "kind"])["value"]
    assert added["22", "compensation"] == 3 * million
    assert added["22", "production_taxes"] == million
    assert len(added) == 6
    assert found["io_imports"]["value"].sum() == 2 * million
    with pytest.raises(LayoutError, match="no sheet called 2023"):
        pd.DataFrame([[1]]).to_excel(tmp_path / "IOMake_Before_Redefinitions_1_Summary.xlsx")
        (tmp_path / "IOMake_Before_Redefinitions_1997-2023_Summary.xlsx").unlink()
        bea_io_summary.parse(tmp_path)


def test_tables_laid_out_as_published(tmp_path: Path) -> None:
    """Names sit under the codes, totals have no code, notes follow, and scrap is a product."""

    def published(name: str, columns: list[Any], rows: list[list[Any]]) -> None:
        names = [None if code is None else f"name of {code}" for code in columns]
        body = [
            ["A title"],
            ["(Millions of dollars)"],
            [None, "Industries/Commodities", *columns],
            ["IOCode", "Name", *names],
            *rows,
            [None, None],
            ["Note. Detail may not add to total due to rounding."],
        ]
        with pd.ExcelWriter(tmp_path / name) as book:
            even(body).to_excel(book, sheet_name="2023", header=False, index=False)

    published(
        "IOMake_Before_Redefinitions_PRO_1997-2023_Summary.xlsx",
        ["111CA", "22", "Used", "Other", None],
        [["111CA", "Farms", 4, "...", 1, "...", 5], ["22", "Utilities", 1, 8, 2, "...", 11],
         [None, "Total Commodity Output", 5, 8, 3, "...", 16]],
    )  # fmt: skip
    published(
        "IOUse_Before_Redefinitions_PRO_1997-2023_Summary.xlsx",
        ["111CA", "22", None, "F010", None],
        [["111CA", "Farms", 1, 1, 2, 3, 5], ["Used", "Scrap", -1, 2, 1, 2, 3],
         [None, "Total Intermediate", 0, 3, 3, "...", "..."],
         ["V001", "Pay", 1, 3, 4, None, None], ["V002", "Taxes", 1, 1, 2, None, None],
         ["V003", "Surplus", 3, 4, 7, None, None], [None, "Total Value Added", 5, 8, 13]],
    )  # fmt: skip
    published(
        "ImportMatrices_Before_Redefinitions_SUM_1997-2023.xlsx",
        ["111CA", "22", "T001", "F010"],
        [["111CA", "Farms", "...", 1, 1, 1], ["Other", "Not made here", 2, "...", 2, "..."]],
    )
    found = parse.parse_source("bea_io_summary", tmp_path)
    million = 1e6 / 4
    make = found["io_make"].set_index(["industry", "commodity"])["value"] / million
    assert make["22"].to_dict() == {"111CA": 1, "22": 8, "Used": 2, "Other": 0}
    assert make.sum() == 16
    use = found["io_use"].set_index(["commodity", "buyer"])["value"] / million
    assert use["Used"].to_dict() == {"111CA": -1, "22": 2, "F010": 2}
    assert len(use) == 6
    assert found["io_value_added"]["value"].sum() == 13 * million
    assert found["io_imports"]["value"].sum() == 4 * million


def test_national_accounts(tmp_path: Path) -> None:
    (tmp_path / "NipaDataA.txt").write_text(
        '%SeriesCode,Period,Value\nA191RC,2023,"27,000"\nA191RC,2024,"29,000"\nA191RX,2023,"9"\n'
    )
    (tmp_path / "SeriesRegister.txt").write_text(
        "%SeriesCode,SeriesLabel,MetricName,CalculationType,DefaultScale\n"
        "A191RC,GDP,Current Dollars,Level,-6\nA191RX,GDP,Chained Dollars,Level,-6\n"
    )
    found = parse.parse_source("bea_nipa", tmp_path)["national_accounts"]
    assert found.to_numpy().tolist() == [["A191RC", "GDP", 2023, 27_000 * 1e6 / 4]]


def test_spending_bridge(tmp_path: Path) -> None:
    columns = [
        "NIPA Line",
        "PCE Category",
        "Commodity Code",
        "Commodity Description",
        "Producers' Value",
        "Transportation",
        "Wholesale",
        "Retail",
        "Purchasers' Value",
    ]
    rows: list[list[Any]] = [
        [1, "Clothing and footwear", "315AL", "Apparel", 10, 1, 2, 7, 20],
        [2, "Clothing and footwear", "315AL", "Apparel", 10, 1, 2, 7, 20],
        [None, "Total", None, None, 20, 2, 4, 14, 40],
    ]
    with pd.ExcelWriter(tmp_path / "PCEBridge_Summary.xlsx") as book:
        even([["Title"], columns, *rows]).to_excel(
            book, sheet_name="2023", header=False, index=False
        )
    found = parse.parse_source("bea_pce_bridge", tmp_path)["spending_bridge"]
    assert len(found) == 1
    assert found.iloc[0, 2:].tolist() == [20e6 / 4, 2e6 / 4, 4e6 / 4, 14e6 / 4]


def test_spending_bridge_with_headings_on_two_rows(tmp_path: Path) -> None:
    top = [None] * 4 + ["Producers' Value", "Transportation Costs", "Trade Margins", None, "All"]
    below = ["NIPA Line", "PCE Category", "Commodity Code", "Commodity Description"]
    row = [5, "New motor vehicles ", "3361MV", "Motor vehicles", 10, 1, 2, 7, 20]
    with pd.ExcelWriter(tmp_path / "PCEBridge_Summary.xlsx") as book:
        even([["Title"], top, [*below, None, None, "Wholesale", "Retail"], row]).to_excel(
            book, sheet_name="2023", header=False, index=False
        )
    found = parse.parse_source("bea_pce_bridge", tmp_path)["spending_bridge"]
    assert found.to_numpy().tolist() == [
        ["Motor vehicles and parts", "3361MV", 10e6 / 4, 1e6 / 4, 2e6 / 4, 7e6 / 4]
    ]


def test_price_levels(tmp_path: Path) -> None:
    def row(place: str, name: str, measure: str, value: str) -> dict[str, str]:
        return {"GeoFIPS": place, "GeoName": name, "Description": measure, "2023": value}

    write(
        tmp_path,
        "PARPP_PORT_2008_2023.csv",
        [
            row(' "39998"', "Ohio (Metropolitan Portion)", "RPPs: All items", "93.5"),
            row(' "39999"', "Ohio (Nonmetropolitan Portion)", "RPPs: All items", "85"),
            row(' "39998"', "Ohio (Metropolitan Portion)", "RPPs: Goods", "97"),
            row(' "39000"', "Ohio", "RPPs: All items", "92"),
            row(' "11999"', "D.C. (Nonmetropolitan Portion)", "RPPs: All items", "(NA)"),
        ],
    )
    found = parse.parse_source("bea_rpp", tmp_path)["price_parities"]
    assert found.to_numpy().tolist() == [["39", True, 0.935], ["39", False, 0.85]]


# --- jobs and pay ---


def test_job_matrix_drops_everything_after_the_base_year() -> None:
    def row(industry: str, kind: str, job: str, level: str, jobs: object) -> dict[str, object]:
        return {
            "Industry title": "x",
            "Industry code": industry,
            "Industry type": kind,
            "Occupation code": job,
            "Occupation type": level,
            "2023 Employment": jobs,
            "2033 Employment": 999,
            "Employment change, 2023-2033": 999,
            "Projected 2033 percent of industry": 999,
        }

    raw = pd.DataFrame(
        [
            row("TE1200", "Summary", "00-0000", "Summary", 8.0),
            row("TE1100", "Line Item", "11-1011", "Line Item", 2.0),  # self-employed
            row("230000", "Summary", "00-0000", "Summary", 4.0),  # 1 isn't shown by occupation
            row("230000", "Summary", "11-1011", "Line Item", 3.0),
            row("236100", "Line Item", "11-1011", "Line Item", 1.5),  # already in 230000
            row("6110Y0", "Summary", "11-1011", "Line Item", 1.0),
            row("5136A9", "Summary", "00-0000", "Summary", 3.0),
            row("5136A9", "Summary", "11-1011", "Line Item", 3.0),
            row("519000", "Line Item", "11-1011", "Line Item", 2.0),
        ]
    )
    found = bls_nem.base_year_jobs(raw)
    jobs = found.set_index("industry")["jobs"].to_dict()
    assert jobs == {
        "230000": 4000.0,
        "999200": 1000.0,  # public schools
        "519000": 2000.0,
        "513100": 1000.0,  # the rest of a subtotal that spans three industries
    }
    assert set(found["occupation"]) == {"11-1011"}
    with pytest.raises(LayoutError, match="add up to"):
        bls_nem.base_year_jobs(raw[raw["Industry code"] != "230000"])
    kept = drop_columns(raw, ["change"], 2023)
    assert not [name for name in kept if "2033" in name or "change" in name]
    with pytest.raises(LayoutError, match="2023 Employment"):
        bls_nem.base_year_jobs(raw.drop(columns="2023 Employment"))


def pay_row(**changes: object) -> dict[str, object]:
    return {
        "AREA": 99,
        "AREA_TYPE": 1,
        "NAICS": "000000",
        "I_GROUP": "cross-industry",
        "OWN_CODE": 1235,
        "OCC_CODE": "11-1011",
        "OCC_TITLE": "Chief Executives",
        "O_GROUP": "detailed",
        "TOT_EMP": 100,
        "A_MEAN": 208_000,
        "H_MEAN": 100,
    } | changes


def test_pay_by_industry_and_state() -> None:
    raw = [
        pay_row(),
        pay_row(NAICS="236100", I_GROUP="4-digit", A_MEAN="*", H_MEAN="*"),
        pay_row(NAICS="236100", I_GROUP="4-digit", OWN_CODE=5, TOT_EMP=10),
        pay_row(NAICS="236", I_GROUP="3-digit"),
        pay_row(AREA=6, AREA_TYPE=2, A_MEAN="*", H_MEAN=50),
        pay_row(OCC_CODE="11-0000", O_GROUP="major"),
        pay_row(AREA=10180, AREA_TYPE=4),
    ]
    found = bls_oews.pay_tables(pd.DataFrame(raw))
    by_industry = schemas.check_table("wages_by_industry", found["wages_by_industry"])
    assert by_industry["industry"].tolist() == ["000000", "236100"]
    assert by_industry["wage"].fillna(-1).tolist() == [52_000, -1]
    assert by_industry["missing"].tolist() == ["", "*"]
    by_state = schemas.check_table("wages_by_state", found["wages_by_state"])
    assert by_state.to_numpy().tolist() == [["06", "11-1011", 100.0, 50.0 * 520, ""]]
    assert found["occupations"].to_numpy().tolist() == [["11-1011", "Chief Executives"]]


def turnover_rows() -> str:
    head = "series_id\tyear\tperiod\tvalue\tfootnote_codes\n"
    base = "JTU23000000000000{}{}\t{}\t{}\t {}\t\n"
    rows = [
        base.format("0QU", "R", 2023, "M01", 2.0),
        base.format("0QU", "R", 2023, "M02", 3.0),
        base.format("0QU", "R", 2023, "M13", 9.0),
        base.format("0QU", "L", 2023, "M01", 150),
        base.format("0QU", "R", 2022, "M01", 9.0),
        base.format("1QU", "R", 2023, "M01", 9.0),
        base.format("0TS", "R", 2023, "M01", 9.0),
    ]
    return head + "".join(rows)


def test_turnover(tmp_path: Path) -> None:
    (tmp_path / "jt.data.1.AllItems").write_text(turnover_rows())
    found = parse.parse_source("bls_jolts", tmp_path)["turnover"]
    assert found.to_numpy().tolist() == [["230000", "quits", 0.025]]


# --- tasks ---


def test_working_conditions_go_by_either_name() -> None:
    assert set(onet_db.SHORT_NAMES.values()) | {"Consequence of Error"} == set(onet_db.CONTEXT)


def test_task_ratings() -> None:
    def row(scale: str, category: object, value: float) -> dict[str, object]:
        return {
            "onet_occupation": "11-1011.00",
            "task": "7",
            "scale": scale,
            "category": category,
            "value": value,
        }

    raw = pd.DataFrame(
        [
            row("IM", np.nan, 4.2),
            row("RT", np.nan, 80),
            row("FT", 5, 75.0),
            row("FT", 4, 25.0),
            row("FT", 1, 0.0),
        ]
    )
    found = schemas.check_table("task_ratings", onet_db.summarise_ratings(raw))
    assert found.iloc[0].tolist() == ["7", "11-1011.00", 4.2, 0.75 * 250 + 0.25 * 120, 0.8]


@pytest.mark.parametrize("titles_apart", [False, True])
def test_task_database(tmp_path: Path, titles_apart: bool) -> None:
    job = "O*NET-SOC Code"
    tab = "\t"
    write(tmp_path, "Task Statements.txt", [{job: "11-1011.00", "Task ID": 7, "Task": "Plan"}], tab)
    ratings = [("IM", "n/a", 4.0), ("RT", "n/a", 90.0), ("FT", "5", 100.0)]
    write(
        tmp_path,
        "Task Ratings.txt",
        [
            {job: "11-1011.00", "Task ID": 7, "Scale ID": s, "Category": c, "Data Value": v}
            for s, c, v in ratings
        ],
        tab,
    )
    write(
        tmp_path,
        "Tasks to DWAs.txt",
        [{job: "11-1011.00", "Task ID": 7, "DWA ID": "4.A.1", "DWA Title": "Plan work"}],
        tab,
    )
    if titles_apart:
        write(
            tmp_path,
            "Tasks to DWAs.txt",
            [{job: "11-1011.00", "Task ID": 7, "DWA ID": "4.A.1"}],
            tab,
        )
        names = [
            {"DWA ID": "4.A.1", "DWA Title": "Plan work"},
            {"DWA ID": "4.A.2", "DWA Title": "Dig"},
        ]
        write(tmp_path, "DWA Reference.txt", names, tab)
    context = {job: "11-1011.00", "Element Name": onet_db.CONTEXT[1], "Data Value": 3.5}
    if titles_apart:
        context["Element Name"] = "Deal With External Customers"
    write(
        tmp_path,
        "Work Context.txt",
        [context | {"Scale ID": "CX"}, context | {"Scale ID": "CXP"}],
        tab,
    )
    related = {job: "11-1011.00", "Related O*NET-SOC Code": "11-1021.00"}
    write(
        tmp_path,
        "Related Occupations.txt",
        [
            related | {"Relatedness Tier": "Primary-Short"},
            {
                job: "11-1011.00",
                "Related O*NET-SOC Code": "15-1252.00",
                "Relatedness Tier": "Supplemental",
            },
        ],
        tab,
    )
    title = {job: "11-1011.00", "Alternate Title": "CEO", "Short Title": "n/a", "Source(s)": "01"}
    write(tmp_path, "Alternate Titles.txt", [title, title | {"Source(s)": "08"}], tab)
    found = parse.parse_source("onet_db", tmp_path)
    assert found["tasks"].iloc[0].tolist() == ["7", "11-1011.00", "Plan"]
    assert found["task_ratings"]["times_a_year"].tolist() == [250.0]
    assert found["work_context"]["value"].tolist() == [3.5]
    assert found["work_context"]["element"].tolist() == [onet_db.CONTEXT[1]]
    assert found["task_activities"].to_numpy().tolist() == [["7", "4.A.1", "Plan work"]]
    assert found["related_occupations"].to_numpy().tolist() == [["11-1011.00", "11-1021.00"]]
    assert found["job_titles"].to_numpy().tolist() == [["11-1011.00", "CEO"]]


def test_moves_between_jobs() -> None:
    def seen(month: int, line: int, **changes: object) -> dict[str, object]:
        return {
            "home": "1",
            "home_2": "1",
            "line": line,
            "year": 2023,
            "month": month,
            "age": 40,
            "sex": 1,
            "work": 1,
            "occupation": 10,
            "same_employer": -1,
            "weight": 2.0,
        } | changes

    people = pd.DataFrame(
        [
            seen(12, 1, year=2022, work=3),  # found work in January, across the year's end
            seen(1, 1, occupation=20),
            seen(1, 2),
            seen(2, 2, occupation=20, same_employer=2),  # a new employer
            seen(1, 3),
            seen(2, 3, occupation=20, same_employer=1),  # same employer: not a move
            seen(1, 4),
            seen(2, 4, occupation=20, same_employer=2, sex=2),  # someone else
            seen(1, 5, work=4),
            seen(3, 5),  # not seen in between
        ]
    )
    found = census_cps_basic.moves_between(people)
    assert found.to_numpy().tolist() == [["0010", "0020", 4.0]]


def test_people_who_leave_work_to_look_for_another_job() -> None:
    """Counted in the month they had a job, by its industry group, and apart for government."""

    def seen(month: int, line: int, **changes: object) -> dict[str, object]:
        return {
            "home": "1",
            "home_2": "1",
            "line": line,
            "year": 2023,
            "month": month,
            "age": 40,
            "sex": 1,
            "work": 1,
            "industry": 3,
            "employer": 4,
            "reason": -1,
            "weight": 2.0,
        } | changes

    people = pd.DataFrame(
        [
            seen(1, 1),
            seen(2, 1, work=4, reason=1),  # laid off and looking
            seen(1, 2, weight=6.0),
            seen(2, 2),  # still at work
            seen(12, 3, year=2022),
            seen(1, 3, year=2023, work=3, reason=4),  # counted in 2022; left the job
            seen(1, 4, employer=3),
            seen(2, 4, work=5),  # a local government worker who stopped working altogether
            seen(1, 5, work=3),
            seen(2, 5),  # found work, which isn't leaving it
            seen(1, 6),
            seen(2, 6, work=4, sex=2),  # someone else
        ]
    )
    found = census_cps_basic.leaving_work(people)
    assert found.to_numpy().tolist() == [
        [2022, 3, False, 2.0, 2.0, 0.0],
        [2023, 3, False, 8.0, 2.0, 2.0],
        [2023, 3, True, 2.0, 0.0, 0.0],
    ]


def test_job_seekers_who_lost_their_job_and_how_long_they_have_looked() -> None:
    """Laid off, let go and the end of a temporary job count; quitting and starting out don't."""
    heads = ["year", "work", "industry", "employer", "reason", "spell", "weight"]
    rows = [
        (2023, 4, 3, 4, 1, 5, 1.0),
        (2023, 3, 3, 4, 2, 30, 2.0),
        (2023, 4, 3, 4, 3, 5, 3.0),
        (2023, 4, 3, 4, 4, 9, 4.0),  # quit
        (2023, 4, 3, 2, 1, 9, 5.0),  # a state employee
        (2023, 4, -1, -1, 6, 2, 6.0),  # looking for a first job
        (2023, 1, 3, 4, -1, -1, 7.0),  # at work
    ]
    people = pd.DataFrame(rows, columns=heads)
    assert census_cps_basic.job_losers(people).to_numpy().tolist() == [
        [2023, -1, False, 6.0, 0.0],
        [2023, 3, False, 10.0, 6.0],
        [2023, 3, True, 5.0, 5.0],
    ]
    assert census_cps_basic.job_loss_spells(people).to_numpy().tolist() == [
        [2023, 5, 4.0],
        [2023, 9, 5.0],
        [2023, 30, 2.0],
    ]


def test_moves_are_read_from_monthly_files(tmp_path: Path) -> None:
    """The column of the occupation has two names, and weights are in ten-thousandths."""
    for month, column, job in (("jan21", "peio1ocd", 10), ("feb21", "ptio1ocd", 20)):
        row = {"hrhhid2": "1", "pulineno": 1, "hryear4": 2021, "prtage": 40, "pesex": 1,
               "hrmonth": 1 if month == "jan21" else 2, "pemlr": 1, column: job, "puiodp1": 2,
               "pwsswgt": 20_000, "hrhhid": "01", "pecert1": 1, "pecert2": 1,
               "pecert3": 1, "prmjind1": 7, "peio1cow": 4, "pruntype": -1,
               "prunedur": -1}  # fmt: skip
        rows = [row, row | {"pulineno": 2, "pwsswgt": -1}]
        if month == "jan21":  # someone laid off 6 weeks ago, seen once
            rows.append(row | {"pulineno": 3, "pemlr": 4, column: 0, "pruntype": 1, "prunedur": 6})
        write(tmp_path, f"{month}pub.csv", rows)
    tables = parse.parse_source("census_cps_basic", tmp_path)
    assert tables["occupation_moves"].to_numpy().tolist() == [["0010", "0020", 2.0]]
    assert tables["licences"]["licensed"].tolist() == [2.0, 2.0]
    assert tables["leaving_work"].to_numpy().tolist() == [[2021, 7, False, 2.0, 0.0, 0.0]]
    assert tables["job_losers"].to_numpy().tolist() == [[2021, 7, False, 2.0, 2.0]]
    assert tables["job_loss_spells"].to_numpy().tolist() == [[2021, 6, 2.0]]


def test_licences_are_counted_by_occupation() -> None:
    """Only licences that a government issues and the job requires count, for people in work."""
    heads = ["occupation", "work", "licence", "by_government", "for_job", "weight"]
    rows = [
        (10, 1, 1, 1, 1, 3.0),
        (10, 2, 1, 1, 2, 1.0),  # the job doesn't need it
        (10, 1, 1, 2, 1, 1.0),  # a private certificate
        (10, 1, 2, -1, -1, 5.0),
        (10, 3, 1, 1, 1, 9.0),  # out of work
        (20, 1, 2, -1, -1, 4.0),
    ]
    found = census_cps_basic.licences(pd.DataFrame(rows, columns=heads))
    assert found.to_numpy().tolist() == [["0010", 10.0, 3.0], ["0020", 4.0, 0.0]]


# --- companies ---


def test_jobs_by_company_size(tmp_path: Path) -> None:
    def row(state: str, size: str, jobs: object) -> list[object]:
        return [state, "x", "311000", "Food", size, 1, jobs]

    heads = ["State", "State Name", "NAICS", "Title", "Enterprise\nSize", "Firms", "Employment"]
    rows = [
        row("00", "01: Total", 100),
        row("00", "02: <5 employees", 5),
        row("00", "05: <20 employees", 20),
        row("00", "09: 500+ employees", 50),
        row("39", "01: Total", 7),
    ]
    even([["Title"], heads, *rows]).to_excel(
        tmp_path / "us_state_naics_detailedsizes_2022.xlsx", header=False, index=False
    )
    found = parse.parse_source("census_susb", tmp_path)["company_sizes"]
    assert found.set_index("size")["jobs"].to_dict() == {"small": 20, "medium": 30, "large": 50}


def test_jobs_by_company_size_when_big_companies_are_in_several_classes(tmp_path: Path) -> None:
    heads = ["State", "State Name", "NAICS", "Title", "Enterprise Size", "Firms", "Employment"]
    classes = {"01: Total": 100, "02: <5 employees": 5, "06: <20 employees": 20,
               "07: 20-24 employees": 10, "19: <500 employees": 55, "20: 500-749 employees": 15,
               "26: 5,000+ employees": 30}  # fmt: skip
    rows = [["00", "x", "311", "Food", name, 1, jobs] for name, jobs in classes.items()]
    rows += [["00", "x", "312", "Drinks", "01: Total", 1, 8]]  # no smaller companies are listed
    rows += [["00", "x", "312", "Drinks", "26: 5,000+ employees", 1, 8]]
    even([["Title"], heads, *rows]).to_excel(
        tmp_path / "us_state_naics_detailedsizes_2022.xlsx", header=False, index=False
    )
    found = parse.parse_source("census_susb", tmp_path)["company_sizes"]
    by_size = found.pivot(index="industry", columns="size", values="jobs")
    assert by_size.loc["311"].to_dict() == {"small": 20, "medium": 35, "large": 45}
    assert by_size.loc["312"].to_dict() == {"small": 0, "medium": 0, "large": 8}


def test_concentration_as_published(tmp_path: Path) -> None:
    rows = [
        {"NAICS2022": "311", "CONCENFI": "001", "CONCENFI_LABEL": "All firms", "VAL_PCT": "100"},
        {"NAICS2022": "311", "CONCENFI": "604", "CONCENFI_LABEL": "4 largest firms",
         "VAL_PCT": "25.5"},
        {"NAICS2022": "311", "CONCENFI": "608", "CONCENFI_LABEL": "8 largest firms",
         "VAL_PCT": "40"},
        {"NAICS2022": "312", "CONCENFI": "604", "CONCENFI_LABEL": "4 largest firms",
         "VAL_PCT": "D"},
    ]  # fmt: skip
    write(tmp_path, "EC2200SIZECONCEN.dat", rows, "|")
    found = parse.parse_source("census_concentration", tmp_path)["concentration"]
    assert found.to_numpy().tolist() == [["311", 0.255]]
    write(tmp_path, "EC2200SIZECONCEN.dat", rows[:1], "|")
    with pytest.raises(LayoutError, match="four largest"):
        parse.parse_source("census_concentration", tmp_path)


def test_concentration(tmp_path: Path) -> None:
    rows = [
        {"NAICS2022": "311", "CONCENFI": "804", "RCPCONCEN": "25.5"},
        {"NAICS2022": "311", "CONCENFI": "808", "RCPCONCEN": "40"},
        {"NAICS2022": "312", "CONCENFI": "804", "RCPCONCEN": "D"},
    ]
    write(tmp_path, "EC2200SIZECONCEN.dat", rows, "|")
    found = parse.parse_source("census_concentration", tmp_path)["concentration"]
    assert found.to_numpy().tolist() == [["311", 0.255]]


def test_ai_use_in_the_base_year() -> None:
    question = "In the last two weeks, did this business use Artificial Intelligence (AI)?"
    answers = pd.DataFrame(
        {
            "Sector": ["31", "31", "52"],
            "Question": [question, question, "Will this business use AI?"],
            "Answer": ["Yes", "No", "Yes"],
            "202319": ["4%", "96%", "9%"],
            "202320": ["6%", "94%", "9%"],
            "202401": ["50%", "50%", "9%"],
        }
    )
    dates = pd.DataFrame(
        {
            "Smpdt": [202319, 202320, 202401],
            "Ref Start": ["2023-09-11", "2023-09-25", "2024-01-01"],
        }
    )
    found = schemas.check_table("ai_use", census_btos.share_using_ai(answers, dates))
    assert found.to_numpy().tolist() == [["31", 0.05]]


def test_ai_use_as_published(tmp_path: Path) -> None:
    """A sector needs answers from half the rounds. Everyone's answer has a sheet of its own."""
    question = "In the last two weeks, did this business use Artificial Intelligence (AI) in ...?"
    rounds = ["202401", "202321", "202320", "202319"]

    def rows(answers: dict[str, list[str]]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"Sector": sector, "Question": question, "Answer": "Yes"}
                | dict(zip(rounds, shares, strict=True))
                for sector, shares in answers.items()
            ]
        )

    with pd.ExcelWriter(tmp_path / "AI%20Core%20Questions.xlsx") as book:
        sectors = {
            "31": ["9%", "2%", "S", "4%"],
            "55": ["9%", "S", "S", "10%"],
            "XX": ["9%", "5%", "5%", "5%"],
        }
        rows(sectors).to_excel(book, sheet_name="Sector Estimates", index=False)
        everyone = rows({"": ["9%", "3%", "4%", "5%"]}).drop(columns="Sector")
        everyone.loc[1, "Question"] = None  # notes follow the table
        everyone.to_excel(book, sheet_name="National Estimates", index=False)
        starts = ["01/01/2024", "09/25/2023", "09/11/2023", "08/28/2023"]
        pd.DataFrame({"Smpdt": rounds, "Ref Start": starts}).to_excel(
            book, sheet_name="Collection and Reference Dates", index=False
        )
    found = parse.parse_source("census_btos", tmp_path)["ai_use"].set_index("sector")["share"]
    assert found.to_dict() == pytest.approx({"31": 0.03, census_btos.EVERYONE: 0.04})


def test_a_survey_that_did_not_ask_about_ai_in_the_base_year() -> None:
    question = "In the last two weeks, did this business use Artificial Intelligence (AI)?"
    answers = pd.DataFrame(
        {"Sector": ["31"], "Question": [question], "Answer": ["Yes"], "202319": ["."]}
    )
    dates = pd.DataFrame({"Smpdt": [202319], "Reference Period Start": ["2023-09-11"]})
    with pytest.raises(LayoutError, match="no answers about AI from 2023"):
        census_btos.share_using_ai(answers, dates)


def test_share_ownership(tmp_path: Path) -> None:
    (tmp_path / "l223.csv").write_text(
        "date,FL893064105.A,FL263064105.A,FL153064105.A\n2022,90,18,1\n2023,100,20,1\n"
    )
    found = parse.parse_source("fed_financial_accounts", tmp_path)["share_ownership"]
    now = found[found["year"] == 2023].set_index("series")["value"]
    assert now.to_dict() == {"FL893064105": 100e6, "FL263064105": 20e6}


def test_share_ownership_as_published(tmp_path: Path) -> None:
    """The table was renumbered and its series renamed. Americans' foreign shares aren't counted."""
    (tmp_path / "l223.csv").write_text("date,LM263092305.Q\n2023:Q4,5\n")
    (tmp_path / "l224.csv").write_text(
        "date,LM893064105.Q,LM263164100.Q,LM893064105.Q,LM263064105.Q\n"
        "2023:Q3,1,1,1,1\n2023:Q4,100,20,100,16\n1945:Q4,10,ND,10,1\n"
    )
    found = parse.parse_source("fed_financial_accounts", tmp_path)["share_ownership"]
    now = found[found["year"] == 2023].set_index("series")["value"]
    assert now.to_dict() == {"FL893064105": 80e6, "FL263064105": 16e6}
    (tmp_path / "l224.csv").unlink()
    with pytest.raises(ValueError, match="share ownership"):
        parse.parse_source("fed_financial_accounts", tmp_path)


# --- households ---


def home(serial: str, **changes: object) -> dict[str, object]:
    return {
        "SERIALNO": serial,
        "STATE": "39",
        "PUMA": "00100",
        "REGION": 2,
        "WGTP": 10,
        "TYPEHUGQ": 1,
        "NP": 2,
        "TEN": 3,
        "GRNTP": 1000,
        "SMOCP": np.nan,
        "VALP": np.nan,
        "HINCP": 40_000,
        "BLD": 2,
        "ACR": 1,
        "ADJINC": 1_100_000,
        "ADJHSG": 1_050_000,
    } | changes


def person(serial: str, **changes: object) -> dict[str, object]:
    return {
        "SERIALNO": serial,
        "PWGTP": 11,
        "AGEP": 40,
        "RELSHIPP": 20,
        "MAR": 5,
        "SCHL": 21,
        "ESR": 1,
        "SOCP": "1110XX",
        "OCCP": "0010",
        "NAICSP": "23   ",
        "COW": 1,
        "WAGP": 40_000,
        "SEMP": 0,
        "WKHP": 40,
        "WKWN": 52,
        "HINS1": 1,
        "HINS3": 2,
        "HINS4": 1,
        "SSP": 0,
        "RETP": 0,
        "INTP": 400,
        "OIP": 0,
        "ADJINC": 1_100_000,
    } | changes


def test_survey_households(tmp_path: Path) -> None:
    homes = [
        home("2023HU9", TEN=1, SMOCP=2000, GRNTP=np.nan, VALP=300_000),
        home("2023HU1"),
        home("2023GQ5", TYPEHUGQ=3),
        home("2023HU7", NP=0),
        home("2023HU8", NP=1),
    ]
    people = [
        person("2023HU9", MAR=1),
        person("2023HU9", RELSHIPP=21, MAR=1, ESR=3, WAGP=0, COW=3),
        person("2023HU9", RELSHIPP=25, AGEP=4),
        person("2023HU1", AGEP=70, ESR=6, SSP=20_000, RETP=1_000, WAGP=0, SEMP=-500),
        person("2023HU1", RELSHIPP=34, AGEP=30, ESR=6, WAGP=0, OIP=200),
        person("2023GQ5", RELSHIPP=37),
        person("2023HU8", AGEP=17),
    ]
    write(tmp_path, "psam_husa.csv", homes)
    write(tmp_path, "psam_pusa.csv", people)
    found = parse.parse_source("census_acs_pums", tmp_path)
    table = found["survey_homes"]
    assert table["home"].tolist() == ["0", "1"]  # in order of the survey's own number
    assert table["kind"].tolist() == [HouseholdKind.OTHER, HouseholdKind.COUPLE_PARENTS]
    assert table["tenure"].tolist() == [Tenure.RENT, Tenure.OWN_MORTGAGE]
    assert table["housing_cost"].tolist() == [pytest.approx(3150), pytest.approx(6300)]
    assert table["income"].tolist() == [pytest.approx(11_000)] * 2
    assert table["children_0_4"].tolist() == [0, 1]
    adults = found["survey_adults"]
    assert adults["home"].tolist() == ["0", "0", "1", "1"]
    assert adults["status"].tolist() == [
        Status.RETIRED,
        Status.OUT_OF_WORKFORCE,
        Status.EMPLOYED,
        Status.UNEMPLOYED,
    ]
    assert adults["earnings"].tolist() == [0, 0, pytest.approx(11_000), 0]
    assert adults["social_security"].tolist() == [pytest.approx(5_500), 0, 0, 0]
    assert adults["interest"].tolist() == [pytest.approx(110)] * 4
    assert adults["pension"].tolist() == [pytest.approx(275), 0, 0, 0]
    assert adults["other_income"].tolist() == [0, pytest.approx(55), 0, 0]
    assert adults["employer"].tolist() == [0, 0, 0, 1]
    assert not adults["medicare"].any()
    assert adults["medicaid"].all()
    assert adults["hours"].tolist() == [520] * 4
    assert found["occupation_codes"].to_numpy().tolist() == [["0010", "1110XX"]]
    text = "".join(found[name].to_csv() for name in found)
    assert "2023HU" not in text


def test_area_types() -> None:
    place = pd.Series(["a"] * 3 + ["b"] * 3 + ["c"] * 3)
    building = pd.Series([9, 9, 2, 2, 2, 2, 2, 2, 2])
    acres = pd.Series([1, 1, 1, 3, 2, 1, 1, 1, 1])
    found = census_acs_pums.area_types(place, building, acres)
    assert found[::3].tolist() == [AreaType.CITY, AreaType.RURAL, AreaType.SUBURB]


def test_payments_to_people(tmp_path: Path) -> None:
    row = {"MARSUPWT": 200, "SS_VAL": 4000, "UC_VAL": 0, "SSI_VAL": 0, "PAW_VAL": 8}
    write(tmp_path, "pppub24.csv", [row, row])
    found = parse.parse_source("census_cps_asec", tmp_path)["transfers"].set_index("kind")["value"]
    assert found["social_security"] == 2 * 2 * 4000 / 4
    assert found["assistance"] == 8


def test_wealth_is_in_dollars_of_the_survey_year() -> None:
    summary = pd.DataFrame(
        {
            "family": [11, 12],
            "weight": [5.0, 5.0],
            "age": [40, 70],
            "married": [1, 2],
            "children": [2, 0],
            "school": [4, 1],
            "home": [1, 2],
            "mortgage": [100.0, 0.0],
            "income": [44_000.0, 22_000.0],
            "liquid": [1_100.0, 0.0],
            "cards": [550.0, 0.0],
            "payments": [990.0, 0.0],
            "mortgage_payments": [880.0, 0.0],
            "retirement": [0.0, 0.0],
        }
    )
    answers = pd.DataFrame(
        {
            "family": [12, 11],
            "limit": [-1, 5_000],
            "cards": [0, 500],
            "own_business": [-50, 8_000],
            "other_business": [0, 400],
            "interest": [40, 0],
            "dividends": [0, 80],
        }
    )
    found = schemas.check_table("wealth_homes", fed_scf.tidy(summary, answers))
    first = found.iloc[0]
    assert first["income"] == pytest.approx(10_000)
    assert first["liquid_savings"] == pytest.approx(1_000)
    assert first["card_balance"] == pytest.approx(500)
    assert first["card_limit"] == 5_000
    assert first["debt_payment"] == pytest.approx(300)
    assert first["kind"] == HouseholdKind.COUPLE_PARENTS
    assert found["card_limit"].tolist() == [5_000, 0]
    assert found["business_income"].tolist() == [2_100, 0]
    assert found["own_business"].tolist() == [2_000, 0]
    assert found["dividends"].tolist() == [20, 0]
    assert found["interest"].tolist() == [0, 10]
    assert found["tenure"].tolist() == [Tenure.OWN_MORTGAGE, Tenure.RENT]


def test_savings_and_pay_after_time_out(monkeypatch: pytest.MonkeyPatch) -> None:
    def seen(person_: int, month: int, **changes: object) -> dict[str, object]:
        return {
            "home": "a",
            "address": 11,
            "person": person_,
            "month": month,
            "weight": 3.0,
            "age": 40,
            "relation": 1 if person_ == 1 else 8,
            "region": 2,
            "work": 1,
            "earnings": 4_000.0,
            "income": 5_000.0,
            "savings": 700.0,
        } | changes

    out = {"work": 8, "earnings": np.nan}
    people = pd.DataFrame(
        [
            seen(1, 8),
            *(seen(1, month, **out) for month in (9, 10, 11)),
            seen(1, 12, earnings=3_000.0),
            *(seen(2, month, age=10, **out) for month in range(8, 13)),
        ]
    )
    found = schemas.check_table("savings_check", census_sipp.savings(people))
    assert found.to_numpy().tolist() == [[3.0, HouseholdKind.SINGLE_PARENT, 2, 15_000.0, 700.0]]
    whole = census_sipp.savings(people.assign(income=5_000))
    assert schemas.check_table("savings_check", whole)["income"].tolist() == [15_000.0]
    assert census_sipp.pay_after_spells(people).empty  # one person is too few
    monkeypatch.setattr(census_sipp, "FEWEST_PEOPLE", 1)
    spells = schemas.check_table("pay_after_spells", census_sipp.pay_after_spells(people))
    assert spells.to_numpy().tolist() == [[1, -0.25, 1]]


def test_household_spending(tmp_path: Path) -> None:
    row: dict[str, object] = {f"{line}{part}": 0 for line in LINES for part in ("PQ", "CQ")}
    row |= {"FDHOMEPQ": 400, "FDHOMECQ": 800, "UTILPQ": 500, "TELEPHPQ": 200, "TELEPHCQ": np.nan}
    about = {
        "NEWID": "0012345",
        "FINLWT21": 9_000.5,
        "REGION": 2,
        "MARITAL1": 1,
        "PERSLT18": 1,
        "FAM_SIZE": 3,
        "CUTENURE": 4,
        "FINCBTXM": 80_000,
    }
    write(tmp_path, "fmli231x.csv", [about | row])
    write(tmp_path, "fmli232.csv", [about | row | {"NEWID": "0012346"}])
    found = parse.parse_source("bls_ce_pumd", tmp_path)["spending_homes"]
    assert len(found) == 2 * len(LINES)
    first = found[found["record"] == "0012345"].set_index("line")
    assert first.loc["FDHOME", "amount"] == 1200
    assert first.loc["UTIL", "amount"] == 300  # without the phone bill it includes
    assert first.loc["TELEPH", "amount"] == 200
    assert (first["income"] == 20_000).all()
    assert (first["kind"] == HouseholdKind.COUPLE_PARENTS).all()
    assert (first["tenure"] == Tenure.RENT).all()


def test_tables_are_saved_and_loaded(tmp_path: Path) -> None:
    table = pd.DataFrame({"kind": ["a"], "value": [1.0]})
    parse.save({"transfers": table}, tmp_path / "tidy")
    pd.testing.assert_frame_equal(
        parse.load(tmp_path / "tidy")["transfers"], table, check_dtype=False
    )


# --- past events ---


def test_jobs_by_month(tmp_path: Path) -> None:
    """Only counts of everyone employed, before adjusting for seasons, in thousands."""
    rows = [
        {"series_id": f"{name}  ", "year": 2020, "period": period, "value": value,
         "footnote_codes": ""}
        for name, period, value in (
            ("CEU7072200001", "M02", "12.5"), ("CES7072200001", "M02", "99"),
            ("CEU7072200003", "M02", "14"), ("CEU7000000001", "M02", "50"),
            ("CEU7072251101", "M02", "5"),
        )
    ]  # fmt: skip
    write(tmp_path, "ce.data.0.AllCESSeries", rows, sep="\t")
    codes = {"70722000": "722", "70000000": "-", "70722511": "722511,2"}
    write(tmp_path, "ce.industry",
          [{"industry_code": a, "naics_code": b} for a, b in codes.items()], sep="\t")  # fmt: skip
    found = parse.parse_source("bls_ces", tmp_path)["monthly_jobs"]
    assert found.to_numpy().tolist() == [["722", 2020, 2, 12_500]]


def branches(folder: Path, rows: list[dict[str, Any]], total: int) -> None:
    content = {"meta": {"total": total}, "data": [{"data": row} for row in rows]}
    (folder / "summary").write_text(json.dumps(content))


def test_bank_branches(tmp_path: Path) -> None:
    rows = [
        {"YEAR": "1999", "STNAME": state, "CB_SI": kind, "BRANCHES": 10}
        for state in ("Ohio", "Utah")
        for kind in ("CB", "SI")
    ]
    branches(tmp_path, [*rows, {"YEAR": "2008", "BRANCHES": 60}], 5)
    found = parse.parse_source("fdic_branches", tmp_path)["bank_branches"]
    assert found.to_numpy().tolist() == [[1999, 40], [2008, 60]]
    branches(tmp_path, rows, 5)
    with pytest.raises(LayoutError, match="cut short"):
        parse.parse_source("fdic_branches", tmp_path)
    branches(tmp_path, [{"YEAR": "1999"}], 1)
    with pytest.raises(LayoutError, match="no BRANCHES"):
        parse.parse_source("fdic_branches", tmp_path)


def test_bank_branches_with_totals_in_the_list(tmp_path: Path) -> None:
    """Totals sit beside the states, and some rows are blank. Nothing is counted twice."""
    rows = [
        {"YEAR": "1999", "STNAME": name, "CB_SI": kind, "BRANCHES": count}
        for name, kind, count in (
            ("Ohio", "CB", 10), ("Guam", "CB", 1), ("U.S. States and DC", "CB", 10),
            ("U.S. Territories", "CB", 1), ("All States and Territories", "CB", 11),
            ("All States and Territories", "SI", 4),
        )
    ]  # fmt: skip
    branches(tmp_path, [*rows, {"YEAR": "1999", "STNAME": "Ohio", "CB_SI": "SI"}], 7)
    found = parse.parse_source("fdic_branches", tmp_path)["bank_branches"]
    assert found.to_numpy().tolist() == [[1999, 15]]


def test_bank_tellers(tmp_path: Path) -> None:
    for year, head, jobs in (("oes99nat", "occ_titl", "500,000"), ("oesm08nat", "OCC_TITLE", 600)):
        sheet = io.BytesIO()
        even([["A note"], ["occ_code", head, "tot_emp"], ["43-3071", "Tellers", jobs],
              ["43-3099", "Clerks", 5]]).to_excel(sheet, header=False, index=False)  # fmt: skip
        with zipfile.ZipFile(tmp_path / f"{year}.zip", "w") as archive:
            archive.writestr("field_descriptions.xlsx", b"never opened")
            archive.writestr(f"national_{year}.xlsx", sheet.getvalue())
    found = parse.parse_source("historical_tellers", tmp_path)["bank_tellers"]
    assert found.to_numpy().tolist() == [[1999, 500_000], [2008, 600]]


def test_spending_by_month(tmp_path: Path) -> None:
    names = sorted({name for names in accounts_names().values() for name in names})
    register = [
        {"%SeriesCode": f"R{i}", "SeriesLabel": f"Real spending: {name}",
         "MetricName": "Chained Dollars", "TableId:LineNo": f"T10506:9|T20806:{i}"}
        for i, name in enumerate(names)
    ]  # fmt: skip
    # Fixed assets share some names with consumer spending, and are in other tables.
    assets = register[0] | {"%SeriesCode": "K0", "TableId:LineNo": "FAAt208:3"}
    yearly = register[0] | {"%SeriesCode": "Y0"}  # not in the monthly file
    prices = register[0] | {"%SeriesCode": "P0", "MetricName": "Fisher Price Index"}
    write(tmp_path, "SeriesRegister.txt", [*register, assets, yearly, prices])
    write(tmp_path, "NipaDataM.txt",
          [{"%SeriesCode": code, "Period": "2020M02", "Value": "1,234"}
           for code in ("P0", "K0", *(row["%SeriesCode"] for row in register))])  # fmt: skip
    found = parse.parse_source("bea_nipa_monthly", tmp_path)["monthly_spending"]
    assert found["account"].tolist() == names
    assert found.iloc[0].tolist() == [names[0], 2020, 2, 1234]
    write(tmp_path, "SeriesRegister.txt", register[1:])
    with pytest.raises(LayoutError, match=f"0 monthly series are called {names[0]}"):
        parse.parse_source("bea_nipa_monthly", tmp_path)
