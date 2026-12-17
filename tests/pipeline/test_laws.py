import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from ripple_engine.conventions import Filing
from ripple_engine.rules_eval import earned_income_credit, pension, schedule_tax
from ripple_engine.types import RulesArrays, array_specs

from pipeline import laws as la
from pipeline.states import STATES
from tests.fixtures.toy import law as toy

ROOT = Path(__file__).resolve().parents[2]
FILINGS = ("single", "married", "head")
DOCUMENT = {
    "title": "Invented law",
    "publisher": "Nobody",
    "url": "https://example.test/law.pdf",
    "read_on": "2026-01-02",
    "sha256": "0" * 64,
}
CITED = {
    "effective": "2024-01-01",
    "citation": "Invented law, section 1",
    "documents": {"law": DOCUMENT},
}
NOT_AMOUNTS = ("family", "state")
IN_PARTS = ("child_credit", "earned_income_credit", "payroll", "social_security_taxed")


def sourced(content: dict[str, Any]) -> dict[str, Any]:
    """The file with a source for each of its amounts."""
    names = [name for name in content if name not in (*NOT_AMOUNTS, *IN_PARTS)]
    names += [f"{name}.{part}" for name in IN_PARTS for part in content.get(name, ())]
    return CITED | content | {"sources": {one: [{"document": "law", "at": "1"}] for one in names}}


def schedule(starts: Any, rates: Any) -> list[dict[str, float]]:
    return [{"start": float(s), "rate": float(r)} for s, r in zip(starts, rates, strict=True)]


def toy_files(law: RulesArrays = toy.FULL) -> dict[str, dict[str, Any]]:
    """The invented law of the toy economy, as files a person would fill in."""

    def by_filing(values: Any) -> dict[str, Any]:
        return {name: np.asarray(values[i]).tolist() for i, name in enumerate(FILINGS)}

    def brackets(starts: Any, rates: Any) -> dict[str, Any]:
        return {name: schedule(starts[i], rates[i]) for i, name in enumerate(FILINGS)}

    files: dict[str, dict[str, Any]] = {
        "tax/federal.yaml": {
            "family": "federal_tax",
            "brackets": brackets(law.federal_start, law.federal_rate),
            "standard_deduction": by_filing(law.federal_deduction),
            "dividend_brackets": brackets(
                law.federal_dividend_start, np.tile(law.federal_dividend_rate, (3, 1))
            ),
            "business_deduction": float(law.business_deduction),
            "social_security_taxed": {
                "start": by_filing(law.benefits_taxed_start),
                "share": law.benefits_taxed_share.tolist(),
            },
            "child_credit": {
                "amount": float(law.child_credit),
                "refundable": float(law.child_credit_refundable),
                "earnings_floor": float(law.child_credit_earnings_floor),
                "earnings_rate": float(law.child_credit_earnings_rate),
                "fade_start": by_filing(law.child_credit_fade_start),
                "fade_rate": float(law.child_credit_fade_rate),
            },
            "earned_income_credit": {
                "rate": law.eitc_rate.tolist(),
                "earnings": law.eitc_earnings.tolist(),
                "fade_start": by_filing(law.eitc_fade_start),
                "fade_rate": law.eitc_fade_rate.tolist(),
            },
            "payroll": {
                "social_security_rate": float(law.social_security_rate),
                "social_security_cap": float(law.social_security_cap),
                "medicare_rate": float(law.medicare_rate),
            },
            "corporate_rate": 0.21,
        },
        "ssa.yaml": {
            "family": "retirement",
            "early_age": int(law.pension_age),
            "early_share": float(law.pension_early_share),
            "bends": law.pension_bends.tolist(),
            "shares": law.pension_rates.tolist(),
        },
    }
    for row, state in enumerate(("39", "06")):
        files[f"tax/state_{state}.yaml"] = {
            "family": "state_tax",
            "state": state,
            "brackets": brackets(law.state_start[row], law.state_rate[row]),
            "standard_deduction": by_filing(law.state_deduction[row] - 500),
            "personal_exemption": by_filing(np.full(3, 500.0)),
            "personal_credit": by_filing(law.state_credit[row]),
            "federal_tax_deducted": {
                "share": by_filing(law.state_federal_share[row]),
                "at_most": by_filing(law.state_federal_most[row]),
            },
            "taxes_unemployment_benefits": bool(law.ui_taxed_by_state[row]),
        }
        files[f"ui/{state}.yaml"] = {
            "family": "unemployment_benefit",
            "state": state,
            "share_of_weekly_wage": float(law.ui_share[row]),
            "minimum_weekly": float(law.ui_min[row]),
            "maximum_weekly": float(law.ui_max[row]),
            "maximum_weeks": int(law.ui_weeks[row]),
        }
        files[f"pay/{state}.yaml"] = {
            "family": "minimum_wage",
            "state": state,
            "hourly": float(law.min_wage[row]),
        }
    return {place: sourced(content) for place, content in files.items()}


def write(folder: Path, files: dict[str, dict[str, Any]]) -> Path:
    for place, content in files.items():
        path = folder / place
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(content))
    return folder


def test_files_become_exactly_the_arrays_the_engine_expects(tmp_path: Path) -> None:
    laws = la.read_laws(write(tmp_path, toy_files()))
    rules = la.rules_arrays(laws, ("39", "06"), toy.FULL.price_parities)
    for name in array_specs(RulesArrays):
        np.testing.assert_array_equal(getattr(rules, name), getattr(toy.FULL, name), err_msg=name)


def test_shorter_schedules_are_padded_with_incomes_nobody_reaches(tmp_path: Path) -> None:
    files = toy_files()
    flat = {name: schedule([0], [0.04]) for name in FILINGS}
    files["tax/state_39.yaml"]["brackets"] = flat
    laws = la.read_laws(write(tmp_path, files))
    rules = la.rules_arrays(laws, ("39", "06"), toy.FULL.price_parities)
    assert rules.state_start[0, 0].tolist() == [0.0, la.NO_LIMIT]
    assert rules.state_rate[0, 0].tolist() == [0.04, 0.04]


def test_a_missing_or_unfinished_law_stops_the_build(tmp_path: Path) -> None:
    files = toy_files()
    files["ui/06.yaml"] |= {"placeholder": True, "maximum_weekly": None}
    del files["ui/06.yaml"]["sources"]["maximum_weekly"]
    laws = la.read_laws(write(tmp_path, files))
    assert la.unfinished(laws, ("39", "06")) == ["ui/06.yaml"]
    assert la.unfinished(laws, ("39",)) == []
    with pytest.raises(la.LawError, match=r"1 law files aren't ready, starting with ui/06\.yaml"):
        la.rules_arrays(laws, ("39", "06"), toy.FULL.price_parities)


@pytest.mark.parametrize(
    ("place", "change", "complaint"),
    [
        ("ui/39.yaml", {"maximum_weekly": None}, "maximum_weekly must be filled in"),
        ("ui/39.yaml", {"citation": ""}, "citation"),
        ("ui/39.yaml", {"effective": None}, "effective"),
        ("ui/39.yaml", {"share_of_weekly_wage": 50}, "share_of_weekly_wage"),
        ("ui/39.yaml", {"maximum_months": 6}, "maximum_months"),
        ("ui/39.yaml", {"state": "06"}, "should be called"),
        ("ui/39.yaml", {"family": "benefits"}, "family must be one of"),
        ("tax/state_39.yaml", {"brackets": {name: [] for name in FILINGS}}, "starts at zero"),
        (
            "tax/state_39.yaml",
            {"brackets": dict.fromkeys(FILINGS, schedule([0, 9, 5], [0, 0.1, 0.2]))},
            "lowest to highest",
        ),
    ],
)
def test_mistakes_in_a_file_are_errors(
    tmp_path: Path, place: str, change: dict[str, Any], complaint: str
) -> None:
    write(tmp_path, {place: toy_files()[place] | change})
    with pytest.raises((ValidationError, la.LawError), match=complaint):
        la.read_laws(tmp_path)


PLACE = {"document": "law", "at": "1"}


@pytest.mark.parametrize(
    ("change", "complaint"),
    [
        ({"maximum_weeks": None}, "no source for maximum_weeks"),
        ({"maximum_weeks": []}, "sources.maximum_weeks"),
        ({"maximum_months": [PLACE]}, "maximum_months isn't an amount in this file"),
        ({"maximum_weeks": [PLACE | {"document": "other"}]}, "no document called other"),
        ({"maximum_weeks": [PLACE | {"at": ""}]}, "at"),
    ],
)
def test_every_amount_names_its_source(
    tmp_path: Path, change: dict[str, Any], complaint: str
) -> None:
    content = toy_files()["ui/39.yaml"]
    sources = {name: at for name, at in (content["sources"] | change).items() if at is not None}
    write(tmp_path, {"ui/39.yaml": content | {"sources": sources}})
    with pytest.raises(ValidationError, match=complaint):
        la.read_laws(tmp_path)


def test_each_part_of_a_credit_names_its_source(tmp_path: Path) -> None:
    content = toy_files()["tax/federal.yaml"]
    del content["sources"]["child_credit.fade_rate"]
    with pytest.raises(ValidationError, match=r"no source for child_credit\.fade_rate"):
        la.read_laws(write(tmp_path, {"tax/federal.yaml": content}))


@pytest.mark.parametrize(
    "wrong",
    [{"url": "http://example.test"}, {"sha256": "abc"}, {"read_on": None}, {"publisher": ""}],
)
def test_documents_can_be_found_again(tmp_path: Path, wrong: dict[str, Any]) -> None:
    content = toy_files()["ui/39.yaml"] | {"documents": {"law": DOCUMENT | wrong}}
    with pytest.raises(ValidationError, match=f"documents.law.{next(iter(wrong))}"):
        la.read_laws(write(tmp_path, {"ui/39.yaml": content}))


def test_documents_nobody_uses_are_errors(tmp_path: Path) -> None:
    documents = {"law": DOCUMENT, "spare": DOCUMENT}
    content = toy_files()["ui/39.yaml"] | {"documents": documents}
    with pytest.raises(ValidationError, match="nothing comes from spare"):
        la.read_laws(write(tmp_path, {"ui/39.yaml": content}))


# --- the real federal law, against tables the IRS prints for taxpayers ---


@pytest.fixture(scope="module")
def federal(tmp_path_factory: pytest.TempPathFactory) -> RulesArrays:
    """The committed federal files, with invented states."""
    files = toy_files()
    for place in ("tax/federal.yaml", "ssa.yaml"):
        files[place] = yaml.safe_load((ROOT / "rules" / place).read_text())
    laws = la.read_laws(write(tmp_path_factory.mktemp("rules"), files))
    return la.rules_arrays(laws, ("39", "06"), toy.FULL.price_parities)


# 2023 Tax Table, Instructions for Form 1040: each row taxes the middle of a $50 range.
@pytest.mark.parametrize(
    ("income", "single", "married", "head"),
    [
        (22_275, 2_453, 2_233, 2_359),
        (50_025, 6_313, 5_563, 5_689),
        (75_025, 11_813, 8_563, 10_207),
        (99_975, 17_394, 12_610, 15_788),
    ],
)
def test_income_tax_matches_the_printed_table(
    federal: RulesArrays, income: float, single: int, married: int, head: int
) -> None:
    filing = np.arange(3)
    tax = schedule_tax(
        np.full(3, income), federal.federal_start[filing], federal.federal_rate[filing]
    )
    np.testing.assert_allclose(tax, [single, married, head], atol=0.51)


# 2023 Earned Income Credit Table, Publication 596, for 0, 1, 2 and 3 children.
@pytest.mark.parametrize(
    ("income", "alone", "married"),
    [
        (20_025, (0, 3_995, 6_604, 7_430), (320, 3_995, 6_604, 7_430)),
        (23_225, (0, 3_729, 6_253, 7_079), (75, 3_995, 6_604, 7_430)),
        (45_025, (0, 245, 1_662, 2_488), (0, 1_294, 3_044, 3_869)),
    ],
)
def test_earned_income_credit_matches_the_printed_table(
    federal: RulesArrays, income: float, alone: tuple[int, ...], married: tuple[int, ...]
) -> None:
    children, pay = np.arange(4), np.full(4, float(income))
    for filing, expected in ((Filing.SINGLE, alone), (Filing.MARRIED, married)):
        credit = earned_income_credit(children, pay, pay, np.full(4, int(filing)), federal)
        np.testing.assert_allclose(credit, expected, atol=0.51)


def test_retirement_formula(federal: RulesArrays) -> None:
    """90% of the first $1,115, 32% up to $6,721 and 15% above, cut by 30% at 62."""
    pay = np.array([1_115.0, 6_721.0, 8_000.0])
    full = [1_003.5, 1_003.5 + 1_793.92, 1_003.5 + 1_793.92 + 191.85]
    np.testing.assert_allclose(pension(pay, federal), np.array(full) * 0.7)


def test_state_rates_match_the_tax_that_states_print() -> None:
    """Amounts from each state's own tax table or examples. Tables round, and cover ranges of
    income, so a few dollars of difference are expected."""
    path = ROOT / "tests" / "fixtures" / "state_tax_tables.csv"
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    taxes = {law.state: law for law in la.read_laws(ROOT / "rules") if isinstance(law, la.StateTax)}
    assert len({row["state"] for row in rows}) > 25
    for row in rows:
        brackets = taxes[row["state"]].brackets
        assert brackets is not None
        schedule = getattr(brackets, row["filing"])
        tax = schedule_tax(
            np.array([float(row["taxable_income"])]),
            np.array([[one.start for one in schedule]]),
            np.array([[one.rate for one in schedule]]),
        )
        assert tax[0] == pytest.approx(float(row["tax"]), abs=5), row


def test_committed_law_files_are_valid_and_cited() -> None:
    laws = la.read_laws(ROOT / "rules")
    assert laws
    assert all(law.citation and law.effective for law in laws)


def test_states() -> None:
    assert len(STATES) == 51
    codes = [state.code for state in STATES]
    assert codes == sorted(set(codes))
    assert ("11", "DC", "District of Columbia") in STATES
