"""Write down every adjustment made to the published tables, for anyone to check."""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CrossCheck:
    """Two sources' figures for the same total. tolerance is a share of the second."""

    name: str
    ours: float
    published: float
    tolerance: float

    @property
    def gap(self) -> float:
        return abs(self.ours / self.published - 1)

    @property
    def passed(self) -> bool:
        return self.gap <= self.tolerance


class CrossCheckError(ValueError):
    """Two published sources disagree by more than is allowed."""


def require(checks: Sequence[CrossCheck]) -> None:
    if failed := [check for check in checks if not check.passed]:
        lines = [
            f"{c.name}: {c.ours:,.0f} against {c.published:,.0f} ({c.gap:.2%})" for c in failed
        ]
        raise CrossCheckError("; ".join(lines))


def _shown(value: float) -> str:
    """Amounts as whole numbers, and shares with three decimals."""
    return f"{value:,.0f}" if abs(value) > 1 else f"{value:.3f}"


def report(checks: Sequence[CrossCheck], changes: pd.DataFrame, filled: pd.DataFrame) -> str:
    """The report as plain Markdown, the same for the same inputs."""
    lines = ["# How the published tables were made to agree", "", "## Cross-checks", ""]
    lines += ["| Total | Ours | Published | Gap | Allowed |", "| --- | --- | --- | --- | --- |"]
    lines += [
        f"| {c.name} | {_shown(c.ours)} | {_shown(c.published)} | {c.gap:.2%}"
        f"{'' if c.passed else ' (failed)'} | {c.tolerance:.1%} |"
        for c in checks
    ]
    lines += ["", f"## Cells changed by more than 10% ({len(changes)})", ""]
    lines += ["| Table | Row | Column | Before | After | Change |"]
    lines += ["| --- | --- | --- | --- | --- | --- |"]
    ordered = changes.sort_values(["table", "row", "column"]) if len(changes) else changes
    lines += [
        f"| {row.table} | {row.row} | {row.column} | {row.before:,.0f} | {row.after:,.0f} "
        f"| {row.change:+.0%} |"
        for row in ordered.itertuples()
    ]
    lines += ["", f"## Pay that wasn't published and was filled in ({len(filled)})", ""]
    lines += ["| Industry | Occupation | Dollars a quarter |", "| --- | --- | --- |"]
    lines += [
        f"| {row.industry} | {row.occupation} | {row.wage:,.0f} |" for row in filled.itertuples()
    ]
    return "\n".join(lines) + "\n"
