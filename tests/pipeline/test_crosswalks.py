import numpy as np
import pandas as pd
import pytest

from pipeline.crosswalks import industries as ind
from pipeline.crosswalks import occupations as occ
from pipeline.crosswalks import spending as sp
from pipeline.crosswalks.checks import CrosswalkError, matched
from pipeline.parse.bls_ce_pumd import LINES

JOBS = pd.Series({"11-1011": 10.0, "11-1021": 30.0, "15-1252": 5.0, "47-2181": 0.0, "47-2182": 0.0})


# --- industries ---


def test_there_are_71_industries_and_no_code_is_claimed_twice() -> None:
    assert len(ind.INDUSTRIES) == 71
    codes = [code for group in ind.INDUSTRIES.values() for code in group]
    assert len(codes) == len(set(codes))


@pytest.mark.parametrize(
    ("code", "industry"),
    [
        ("111000", "111CA"),
        ("336111", "3361MV"),
        ("336M", "3361MV"),
        ("52M2", "523"),
        ("52M3", "521CI"),
        ("53M", "532RL"),
        ("3364M1", "3364OT"),
        ("33641", "3364OT"),
        ("541500", "5415"),
        ("541100", "5411"),
        ("541900", "5412OP"),
        ("611110", "61"),
        ("230000", "23"),
        ("999200", "GSLG"),
        ("999100", "GFGN"),
        ("491000", "GFE"),
        ("518210", "514"),
        ("6111", "61"),
        ("31-33", None),
        ("4M", None),
        ("", None),
    ],
)
def test_industry_codes(code: str, industry: str | None) -> None:
    assert ind.industry_of(code) == industry


def test_narrowest_published_group() -> None:
    published = ["300000", "320000", "31-33", "44-45", "340000", "540099", "600000"]
    assert ind.covering("311FT", published) == "31-33"
    assert ind.covering("4A0", published) == "44-45"
    assert ind.covering("HS", published) is None
    assert ind.covering("42", published) is None
    assert ind.covering("61", ["600000", "610000"]) == "610000"


def test_totals_survive_and_gaps_are_reported(tmp_path: object) -> None:
    table = pd.DataFrame({"industry": ["111000", "31-33"], "jobs": [996.0, 4.0]})
    kept = matched(ind.naics_to_bea(table), "bea", "jobs", "test", tmp_path)  # type: ignore[arg-type]
    assert kept["jobs"].tolist() == [1000.0]
    missing = pd.read_csv(tmp_path / "unmatched_test.csv")  # type: ignore[operator]
    assert missing["jobs"].tolist() == [4.0]
    table.loc[1, "jobs"] = 6.0
    with pytest.raises(CrosswalkError, match="6 of 1,002"):
        matched(ind.naics_to_bea(table), "bea", "jobs", "test")


# --- occupations ---


def test_database_codes_share_their_occupation_by_jobs() -> None:
    table = pd.DataFrame({"onet_occupation": ["11-1011.00", "11-1011.03", "15-1252.00"]})
    jobs = pd.Series({"11-1011.00": 3.0, "11-1011.03": 1.0})
    found = occ.onet_to_soc(table, jobs)
    assert found["share"].tolist() == [0.75, 0.25, 1.0]
    equal = occ.onet_to_soc(table, pd.Series(dtype=float))
    assert equal["share"].tolist() == [0.5, 0.5, 1.0]
    assert found["occupation"].tolist() == ["11-1011", "11-1011", "15-1252"]


def test_survey_codes_stand_for_several_occupations() -> None:
    every = list(JOBS.index)
    assert occ.candidates("111021", every) == ["11-1021"]
    assert occ.candidates("1110XX", every) == ["11-1011", "11-1021"]
    assert occ.candidates("472180", every) == ["47-2181", "47-2182"]
    assert occ.candidates("99XXXX", every) == []
    assert occ.candidates("", every) == []
    assert occ.split_code("1110XX", JOBS).tolist() == [0.25, 0.75]
    assert occ.split_code("472180", JOBS).tolist() == [0.5, 0.5]


def test_survey_job_codes_become_standard_ones() -> None:
    pairs = pd.DataFrame({"census": ["0010", "1021"], "standard": ["1110XX", "151252"]})
    found = occ.census_occ_to_soc(pd.Series(["1021", "0010", "9999"]), pairs, JOBS)
    assert found.to_numpy().tolist() == [
        ["0010", "11-1011", 0.25],
        ["0010", "11-1021", 0.75],
        ["1021", "15-1252", 1.0],
    ]


def test_people_are_drawn_into_detailed_occupations() -> None:
    codes = pd.Series(["1110XX"] * 4000 + ["", "999999"])
    drawn = occ.draw_occupations(codes, JOBS, np.random.default_rng(0))
    assert (drawn[:4000] == "11-1021").mean() == pytest.approx(0.75, abs=0.03)
    assert drawn[4000:].tolist() == ["", ""]


def test_survey_codes_finer_than_the_job_tables() -> None:
    """The job tables join home health and personal care aides, buyers, and some counsellors."""
    published = ["13-1020", "21-1012", "21-1018", "31-1120", "31-1131"]
    assert occ.candidates("311122", published) == ["31-1120"]
    assert occ.candidates("131021", published) == ["13-1020"]
    assert occ.candidates("211014", published) == ["21-1018"]
    assert occ.candidates("211012", published) == ["21-1012"]
    assert occ.candidates("311133", published) == []


# --- spending ---


def test_every_survey_line_has_a_category_and_every_category_a_reason() -> None:
    found = sp.spending_to_pce(pd.Series(list(LINES)))
    assert set(found) == set(sp.categories())
    with pytest.raises(CrosswalkError, match="PENSION"):
        sp.spending_to_pce(pd.Series(["PENSION"]))


def test_narrow_spending_lines_belong_to_one_category() -> None:
    """Broad lines stay as they are, except one that two categories share."""
    names = sp.bridge_names()
    lines = pd.Series(["New motor vehicles", "Internet access", "Higher education", "Health care"])
    broad = sp.broad_lines(lines)
    assert broad.tolist() == [
        "Motor vehicles and parts",
        "Internet access",
        "Higher education",
        "Health care",
    ]
    owners = [[key for key, group in names.items() if name in group] for name in broad]
    assert owners == [
        ["vehicles"],
        ["phone_internet_childcare"],
        ["household_services"],
        ["medical_care"],
    ]
    for name in set(sp.spending_lines().values()):
        assert sum(name in group for group in names.values()) == 1, name
    with pytest.raises(CrosswalkError, match="Moon trips"):
        sp.broad_lines(pd.Series(["Moon trips"]))


def test_the_bridge_is_balanced_to_what_households_bought_from_each_industry() -> None:
    """Category totals stay; industry totals become the table's, scaled to the same total; a
    category never starts buying from an industry it didn't."""
    shares = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
    by_category = np.array([100.0, 100.0])
    by_industry = np.array([30.0, 100.0, 70.0]) * 1.01
    found = sp.balance_to_industries(shares, by_category, by_industry)
    np.testing.assert_allclose(found.sum(axis=1), 1.0)
    np.testing.assert_allclose(by_category @ found, [30.0, 100.0, 70.0])
    np.testing.assert_allclose(found, [[0.3, 0.7, 0.0], [0.0, 0.3, 0.7]])
    np.testing.assert_allclose(
        sp.balance_to_industries(found, by_category, by_category @ found), found
    )
    with pytest.raises(CrosswalkError, match="industries \\[2\\]"):
        sp.balance_to_industries(shares[:, [0, 1, 1]] * [1, 1, 0], by_category, by_industry)


def test_categories_buy_from_industries_that_make_carry_and_sell_goods() -> None:
    industries = ["315AL", "42", "441", "445", "484", "481", "53"]
    shares = pd.DataFrame(np.eye(7), index=industries, columns=industries)
    output = pd.Series([50.0, 10.0, 30.0, 10.0, 20.0, 60.0, 1.0], index=industries)
    names = [name for group in sp.accounts_names().values() for name in group]
    bridge = pd.DataFrame(
        {
            "category": names,
            "commodity": "315AL",
            "producers": 50.0,
            "transport": 8.0,
            "wholesale": 12.0,
            "retail": 30.0,
        }
    )
    table = sp.pce_to_industry(bridge, shares, output)
    assert table.shape == (len(sp.categories()), 7)
    np.testing.assert_allclose(table.sum(axis=1), 1.0, atol=1e-15)
    np.testing.assert_allclose(table[0], [0.5, 0.12, 0.225, 0.075, 0.02, 0.06, 0.0])
    with pytest.raises(CrosswalkError, match="no industry makes 999"):
        sp.pce_to_industry(bridge.assign(commodity="999"), shares, output)
    with pytest.raises(CrosswalkError, match="has nothing called"):
        sp.pce_to_industry(bridge[1:], shares, output)
