from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from ripple_engine.types import RulesArrays, array_specs

from pipeline import laws as la
from pipeline.states import STATES
from tests.fixtures.toy import law as toy

ROOT = Path(__file__).resolve().parents[2]
FILINGS = ("single", "married", "head")
CITED = {"effective": "2024-01-01", "citation": "Invented law, section 1"}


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
            "standard_deduction": by_filing(law.state_deduction[row]),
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
        files[f"licensing/{state}.yaml"] = {
            "family": "licensing",
            "state": state,
            "occupations": ["00-0001"],
        }
    return {place: CITED | content for place, content in files.items()}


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


def test_committed_law_files_are_valid_and_cited() -> None:
    laws = la.read_laws(ROOT / "rules")
    assert laws
    assert all(law.citation and law.effective for law in laws)


def test_states() -> None:
    assert len(STATES) == 51
    codes = [state.code for state in STATES]
    assert codes == sorted(set(codes))
    assert ("11", "DC", "District of Columbia") in STATES
