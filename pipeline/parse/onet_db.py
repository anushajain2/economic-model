"""Tasks in each job, how often they are done, and the work activities they belong to."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import has_member, one_member, read_csv

# Times a year for each answer to "how often", from yearly or less to hourly or more. Working
# time is 250 days of 8 hours: one hour in each day for "several times daily" is two a day.
TIMES_A_YEAR = {1: 1, 2: 6, 3: 24, 4: 120, 5: 250, 6: 750, 7: 2000}
PERCENT = 100
_JOB = ("O*NET-SOC Code",)
# Conditions that decide where software can't simply take over, by element name.
CONTEXT = (
    "Face-to-Face Discussions with Individuals and Within Teams",
    "Deal With External Customers or the Public in General",
    "Consequence of Error",
    "Health and Safety of Other Workers",
    "Work Outcomes and Results of Other Workers",
)

# The same conditions under the names that later releases use.
SHORT_NAMES = {
    "Face-to-Face Discussions": CONTEXT[0],
    "Deal With External Customers": CONTEXT[1],
    "Responsible for Others' Health and Safety": CONTEXT[3],
    "Responsibility for Outcomes and Results": CONTEXT[4],
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    def table(name: str, columns: dict[str, str | tuple[str, ...]]) -> pd.DataFrame:
        text = tuple(tidy for tidy in columns if tidy not in ("value", "category"))
        return read_csv(one_member(folder, name), columns, name, separator="\t", text=text)

    tasks = table(
        "Task Statements.txt", {"onet_occupation": _JOB, "task": "Task ID", "statement": "Task"}
    )
    ratings = table(
        "Task Ratings.txt",
        {
            "onet_occupation": _JOB,
            "task": "Task ID",
            "scale": "Scale ID",
            "category": "Category",
            "value": "Data Value",
        },
    )
    linked: dict[str, str | tuple[str, ...]] = {"task": "Task ID", "activity": "DWA ID"}
    named: dict[str, str | tuple[str, ...]] = {"activity": "DWA ID", "title": "DWA Title"}
    if has_member(folder, "DWA Reference.txt"):  # titles may be in a file of their own
        activities = table("Tasks to DWAs.txt", linked).merge(
            table("DWA Reference.txt", named), on="activity", validate="many_to_one"
        )
    else:
        activities = table("Tasks to DWAs.txt", linked | named)
    context = table(
        "Work Context.txt",
        {
            "onet_occupation": _JOB,
            "element": "Element Name",
            "scale": "Scale ID",
            "value": "Data Value",
        },
    )
    related = table(
        "Related Occupations.txt",
        {"before": _JOB, "after": "Related O*NET-SOC Code", "tier": "Relatedness Tier"},
    )
    titles = table("Alternate Titles.txt", {"onet_occupation": _JOB, "title": "Alternate Title"})
    related = related[related["tier"].str.startswith("Primary")]
    context = context.assign(element=context["element"].replace(SHORT_NAMES))
    context = context[(context["scale"] == "CX") & context["element"].isin(CONTEXT)]
    return {
        "tasks": tasks[["task", "onet_occupation", "statement"]],
        "task_ratings": summarise_ratings(ratings),
        "task_activities": activities.drop_duplicates(["task", "activity"]),
        "work_context": context[["onet_occupation", "element", "value"]],
        "job_titles": titles[["onet_occupation", "title"]].drop_duplicates(),
        "related_occupations": related[["before", "after"]].drop_duplicates(),
    }


def summarise_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per task: importance, times a year, and the share of workers who do it."""
    often = ratings[ratings["scale"] == "FT"]
    times = often["value"] * often["category"].astype(float).map(TIMES_A_YEAR)
    found = pd.DataFrame(
        {
            "importance": ratings[ratings["scale"] == "IM"].set_index("task")["value"],
            "relevance": ratings[ratings["scale"] == "RT"].set_index("task")["value"] / PERCENT,
            "times_a_year": times.groupby(often["task"]).sum()
            / often["value"].groupby(often["task"]).sum(),
        }
    ).dropna()
    jobs = ratings.drop_duplicates("task").set_index("task")["onet_occupation"]
    found["onet_occupation"] = jobs.reindex(found.index)
    return found.rename_axis("task").reset_index()[
        ["task", "onet_occupation", "importance", "times_a_year", "relevance"]
    ]
