"""Put the base year, the AI trials and the behaviour measurements together as one snapshot."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ripple_engine.store import pack, unpack
from ripple_engine.types import (
    ArrayBundle,
    BridgeArrays,
    EconomyArrays,
    ExposureArrays,
    HouseholdArrays,
    LabourArrays,
    Meta,
    PolicyArrays,
    RulesArrays,
    Snapshot,
    SnapshotVersions,
    SourceRecord,
    SparseMatrix,
    TransitionArrays,
    array_specs,
)

from pipeline.build import BaseYearData
from pipeline.crosswalks.industries import AI_SUPPLIERS
from pipeline.crosswalks.spending import categories
from pipeline.labels import INDUSTRY_NAMES, OCCUPATION_GROUP_NAMES, category_name
from pipeline.manifest import Manifest
from pipeline.sources import BASE_YEAR
from pipeline.states import STATES
from pipeline.tasks import TaskTable

TRIALS, BEHAVIOUR = "ripple_trials", "ripple_behaviour"
_LAWS = ("rules_tax", "rules_ui", "rules_pay", "rules_ssa")
_SURVEY = "census_acs_pums"
# Where each array comes from. A group's own entry covers arrays without one.
SOURCES: dict[str, tuple[str, ...]] = {
    "economy": ("bea_io_summary",),
    "economy.payout": ("bea_io_summary", "bea_nipa"),
    "economy.corporate_share": ("bea_io_summary", "bea_nipa"),
    "economy.state_corporate_tax": ("bea_io_summary", "bea_nipa"),
    "labour": ("bls_nem", "bls_oews", "bea_io_summary", _SURVEY),
    "labour.cash_share": ("bea_nipa",),
    "labour.quit_rate": ("bls_jolts",),
    "labour.leave_rate": ("census_cps_basic",),
    "labour.job_loss_share": ("census_cps_basic",),
    "labour.ui_take_up": ("census_cps_basic", "bea_nipa", "rules_ui", _SURVEY),
    "labour.vacancy_rate": ("bls_jolts",),
    "labour.hours": (_SURVEY,),
    "labour.occupation_group": ("bls_oews",),
    "exposure": (TRIALS,),
    "exposure.task_weight": ("onet_db", "bls_nem"),
    "exposure.task_activity": ("onet_db",),
    "exposure.limit_discount": ("onet_db", "census_cps_basic"),
    "exposure.H": (TRIALS, "onet_db", "census_cps_basic"),
    "exposure.ai_cost_share": (TRIALS, "ai_price_lists", "bls_oews"),
    "exposure.limit_discount_low": ("onet_db", "census_cps_basic"),
    "exposure.limit_discount_high": ("onet_db", "census_cps_basic"),
    "exposure.kappa": ("census_susb",),
    "exposure.kappa_low": ("census_susb",),
    "exposure.kappa_high": ("census_susb",),
    "exposure.adoption_today": ("census_btos",),
    "households": (_SURVEY,),
    "households.hh_housing_cost": (_SURVEY, "bea_pce_bridge"),
    "households.hh_own_rent": (_SURVEY, "bea_pce_bridge"),
    "households.hh_committed_other": ("bls_ce_pumd", "bea_pce_bridge", "bea_rpp"),
    "households.hh_flexible_budget": ("bls_ce_pumd", "bea_pce_bridge", "bea_rpp"),
    "households.hh_budget_shares": ("bls_ce_pumd", "bea_pce_bridge", _SURVEY, "bea_rpp"),
    "households.hh_liquid_savings": ("fed_scf", "bls_cpi"),
    "households.hh_credit_available": ("fed_scf", "bls_cpi"),
    "households.hh_min_debt_payment": ("fed_scf", "bls_cpi", _SURVEY),
    "households.hh_retirement_savings": ("fed_scf", "bls_cpi"),
    "households.hh_equity_share": ("fed_scf", "bea_nipa"),
    "households.hh_business_part": ("fed_scf", "bea_nipa"),
    "households.hh_dividend_part": ("fed_scf", "bea_nipa"),
    "households.hh_public_income": (_SURVEY, "bea_nipa"),
    "households.hh_social_security": (_SURVEY, "bea_nipa"),
    "households.hh_private_income": (_SURVEY, "fed_scf", "bea_nipa"),
    "households.hh_private_taxed": (_SURVEY, "fed_scf", "bea_nipa"),
    "households.hh_private_dividends": ("fed_scf", "bea_nipa"),
    "households.hh_plan_own": ("fed_scf", "bea_nipa"),
    "households.hh_plan_employer": ("fed_scf", "bea_nipa"),
    "households.hh_other_means": (_SURVEY, "bls_ce_pumd", "fed_scf", "bea_nipa", "bea_pce_bridge"),
    "households.p_wage": (_SURVEY, "bls_oews", "bea_io_summary"),
    "households.p_ui_weekly": (_SURVEY, "bea_nipa", "rules_ui"),
    "rules": _LAWS,
    "rules.price_parities": ("bea_rpp",),
    "transitions": ("census_cps_basic",),
    "transitions.retrain_neighbours": ("onet_db",),
    "transitions.rehire_pay_drop": ("census_sipp",),
    "bridge": ("bea_pce_bridge", "bea_io_summary"),
    "policies": (BEHAVIOUR,),
}


def assemble(
    base: BaseYearData,
    exposure: ExposureArrays,
    policies: PolicyArrays,
    versions: SnapshotVersions,
    sources: Sequence[SourceRecord],
    placeholder: bool = False,
) -> Snapshot:
    """One checked snapshot. placeholder: the trials or the behaviour aren't real measurements."""
    groups: dict[str, ArrayBundle] = {
        "economy": base.economy,
        "labour": base.labour,
        "exposure": exposure,
        "households": base.households,
        "rules": base.rules,
        "transitions": base.transitions,
        "bridge": base.bridge,
        "policies": policies,
    }
    place = {state.code: state.name for state in STATES}

    def labelled(codes: Sequence[str], labels: Sequence[str]) -> list[dict[str, str]]:
        return [{"code": c, "label": n} for c, n in zip(codes, labels, strict=True)]

    def invented(group: str) -> bool:
        return placeholder and group in ("exposure", "policies")

    names = list(categories())
    meta = Meta.model_validate(
        {
            "versions": versions,
            "base_year": BASE_YEAR,
            "placeholder": placeholder,
            "industries": labelled(base.industries, [INDUSTRY_NAMES[i] for i in base.industries]),
            "occupations": labelled(base.occupations, base.occupation_titles),
            "occupation_groups": labelled(
                base.occupation_groups, [OCCUPATION_GROUP_NAMES[g] for g in base.occupation_groups]
            ),
            "activities": labelled(base.tasks.activities, base.tasks.titles),
            "tasks": labelled(base.tasks.tasks, base.tasks.statements),
            "states": labelled(base.states, [place[code] for code in base.states]),
            "spending_categories": labelled(names, [category_name(name) for name in names]),
            "ai_supplier_mask": [code in AI_SUPPLIERS for code in base.industries],
            "n_households": base.households.hh_weight.size,
            "n_persons": base.households.p_household.size,
            "n_household_types": policies.type_keys.shape[0],
            "n_tax_rates": base.rules.federal_rate.shape[1],
            "sources": list(sources),
            "files": {},
            "arrays": {
                f"{group}.{name}": {
                    "dims": spec.dims,
                    "unit": spec.unit,
                    "source_ids": SOURCES.get(f"{group}.{name}", SOURCES[group]),
                    "placeholder": invented(group),
                }
                for group, bundle in groups.items()
                for name, spec in array_specs(type(bundle)).items()
            },
        }
    )
    return Snapshot(meta=meta, **groups)  # type: ignore[arg-type]


def source_records(manifest: Manifest, trials: str, behaviour: str) -> list[SourceRecord]:
    """Every source in the manifest, and Ripple's own two measurements."""
    read = [
        {
            "id": entry.id,
            "title": entry.title,
            "source_type": entry.source_type,
            "release": entry.release,
            "sha256": {file.name: file.sha256 for file in entry.files},
        }
        for entry in manifest.sources
    ]
    own = [
        {"id": TRIALS, "title": "Ripple's AI task trials", "release": trials},
        {"id": BEHAVIOUR, "title": "Ripple's behaviour measurements", "release": behaviour},
    ]
    measured = [one | {"source_type": "ripple_measurement", "sha256": {}} for one in own]
    return [SourceRecord.model_validate(one) for one in (*read, *measured)]


# --- keeping the base year between steps ---

_BUNDLES: Mapping[str, type[ArrayBundle]] = {
    "economy": EconomyArrays,
    "labour": LabourArrays,
    "households": HouseholdArrays,
    "rules": RulesArrays,
    "transitions": TransitionArrays,
    "bridge": BridgeArrays,
}
_NAMES = ("industries", "occupations", "occupation_titles", "occupation_groups", "states")


def save_base(base: BaseYearData, folder: Path) -> None:
    """Write the base year, for the trials, the behaviour measurements and the final snapshot."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in _BUNDLES:
        (folder / f"{name}.npz").write_bytes(pack(getattr(base, name)))
    work = base.tasks
    pd.DataFrame(
        {"task": work.tasks, "statement": work.statements, "activity": work.activity}
    ).to_parquet(folder / "tasks.parquet", index=False)
    pd.DataFrame({"activity": work.activities, "title": work.titles}).to_parquet(
        folder / "activities.parquet", index=False
    )
    base.savings_gaps.to_csv(folder / "savings_check.csv", index=False)
    (folder / "reconciliation.md").write_text(base.report)
    np.savez_compressed(
        folder / "rest.npz",
        kappa=base.kappa,
        adoption_today=base.adoption_today,
        rows=work.weights.rows,
        cols=work.weights.cols,
        values=work.weights.values,
    )
    names: dict[str, Any] = {name: getattr(base, name) for name in _NAMES}
    names |= {"foreign_share": base.foreign_share, "without_tasks": work.without_tasks}
    names["job_titles"] = base.job_titles
    (folder / "names.json").write_text(json.dumps(names, indent=1) + "\n")


def load_base(folder: Path) -> BaseYearData:
    names = json.loads((folder / "names.json").read_text())
    tasks = pd.read_parquet(folder / "tasks.parquet")
    activities = pd.read_parquet(folder / "activities.parquet")
    with np.load(folder / "rest.npz", allow_pickle=False) as rest:
        table = TaskTable(
            tasks=tuple(tasks["task"]),
            statements=tuple(tasks["statement"]),
            activities=tuple(activities["activity"]),
            titles=tuple(activities["title"]),
            weights=SparseMatrix(
                rest["rows"],
                rest["cols"],
                rest["values"],
                (len(tasks), len(names["occupations"])),
            ),
            activity=tasks["activity"].to_numpy(dtype=np.int64),
            without_tasks=tuple(names["without_tasks"]),
        )
        parts: dict[str, Any] = {
            name: unpack(bundle, (folder / f"{name}.npz").read_bytes())
            for name, bundle in _BUNDLES.items()
        }
        labels: dict[str, Any] = {name: tuple(names[name]) for name in _NAMES}
        return BaseYearData(
            **labels,
            **parts,
            job_titles=names["job_titles"],
            tasks=table,
            kappa=rest["kappa"],
            adoption_today=rest["adoption_today"],
            foreign_share=float(names["foreign_share"]),
            report=(folder / "reconciliation.md").read_text(),
            savings_gaps=pd.read_csv(folder / "savings_check.csv"),
        )
