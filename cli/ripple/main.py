"""The `ripple` command. Exit codes: 0 worked, 1 a check failed, 2 the input can't be used."""

import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from pydantic import ValidationError
from ripple_engine.conventions import LARGEST_NOISE, RANGE_FIGURES, Unit
from ripple_engine.decompose import every_order
from ripple_engine.explain import fill_placeholders
from ripple_engine.nodes import engine_graph
from ripple_engine.scenario import Scenario, ScenarioError
from ripple_engine.store import load_snapshot
from ripple_engine.subsample import subsample
from ripple_engine.trace import resolve
from ripple_engine.types import ContractError, Registry, Snapshot, SnapshotVersions

from pipeline.registry import load_registry
from ripple import ROOT, release
from ripple.runs import run_scenario, write
from ripple.scenarios import PRESETS, read_presets, read_scenario
from trials.package import ReleaseError

BAD_INPUT = 2
app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
presets_app, checks_app = typer.Typer(no_args_is_help=True), typer.Typer(no_args_is_help=True)
registry_app, release_app = typer.Typer(no_args_is_help=True), typer.Typer(no_args_is_help=True)
app.add_typer(presets_app, name="presets", help="The scenarios on the website.")
app.add_typer(checks_app, name="checks", help="Compare the model with what happened.")
app.add_typer(registry_app, name="registry", help="The model's parameters.")
app.add_typer(release_app, name="release", help="Data for the website.")

Data = Annotated[Path, typer.Option("--data", help="Folder with the data to run on.")]
Json = Annotated[bool, typer.Option("--json", help="Print JSON instead of text.")]


def say(text: str) -> None:
    typer.echo(text)


def stop(message: str) -> typer.Exit:
    """What to raise when the input can't be used."""
    typer.echo(message, err=True)
    return typer.Exit(BAD_INPUT)


# --- running scenarios ---


def open_data(folder: Path) -> tuple[Snapshot, Registry]:
    if not (folder / "meta.json").is_file():
        raise stop(
            f"there is no data in {folder}. `ripple release build` makes the real data, and "
            "`ripple example` writes a small made-up economy to try things on"
        )
    try:
        snapshot = load_snapshot(folder)
    except (ContractError, ValidationError) as error:
        raise stop(f"the data in {folder} can't be used: {error}") from error
    return snapshot, load_registry(release.REGISTRY)


def changed(scenario: Scenario, runs: int | None, seed: int | None) -> Scenario:
    wanted = {"runs": runs, "seed": seed}
    update = {name: value for name, value in wanted.items() if value is not None}
    return scenario.model_copy(
        update={"uncertainty": scenario.uncertainty.model_copy(update=update)}
    )


@app.command()
def run(
    scenario: Annotated[Path, typer.Argument(help="A scenario file.", exists=True, dir_okay=False)],
    runs: Annotated[int | None, typer.Option(min=1, help="Uncertainty runs.")] = None,
    seed: Annotated[int | None, typer.Option(min=0, help="Seed of all random numbers.")] = None,
    out: Annotated[Path | None, typer.Option(help="Folder for the results.")] = None,
    small: Annotated[
        bool, typer.Option("--subsample", help="Use the smaller population of the website.")
    ] = False,
    processes: Annotated[int | None, typer.Option(min=1, help="Processors to use.")] = None,
    data: Data = release.SNAPSHOT,
    as_json: Json = False,
) -> None:
    """Run one scenario and print its headlines with their likely ranges."""
    snapshot, registry = open_data(data)
    try:
        wanted = changed(read_scenario(scenario, snapshot.meta), runs, seed)
    except (ScenarioError, ValidationError, yaml.YAMLError) as error:
        raise stop(f"{scenario} can't be run: {error}") from error
    if small:
        snapshot = subsample(snapshot)
    description, values = run_scenario(snapshot, registry, wanted, processes=processes)
    if out is not None:
        write(out, description, values)
    say(json.dumps(description) if as_json else headlines(description, registry))


def headlines(description: Mapping[str, Any], registry: Registry) -> str:
    """One line for each headline, for people to read."""
    graph = engine_graph(registry)
    lines = [description["scenario"]["label"]]
    if description["placeholder"]:
        lines.append("MADE-UP NUMBERS: some of the data behind this isn't real.")
    for tile in description["tiles"]:
        unit = resolve(graph, tile["id"]).template.unit

        def shown(
            value: float, unit: Unit | None = unit, level: bool = tile["view"] == "scenario"
        ) -> str:
            text = fill_placeholders("{{n1}}", {"n1": value}, {"n1": unit}, RANGE_FIGURES)
            return text.replace(" percentage points", "%") if level else text

        line = f"{tile['label']}: {shown(tile['central'])}"
        if tile["low"] is not None:
            line += f" (likely {shown(tile['low'])} to {shown(tile['high'])})"
        if tile["outside"]:
            line += ", which is outside its own likely range"
        lines.append(line)
    return "\n".join(lines)


@presets_app.command("build")
def build_presets(
    runs: Annotated[int | None, typer.Option(min=1, help="Uncertainty runs for each.")] = None,
    out: Annotated[Path, typer.Option(help="Folder for the results.")] = ROOT / "data" / "presets",
    processes: Annotated[int | None, typer.Option(min=1, help="Processors to use.")] = None,
    data: Data = release.SNAPSHOT,
) -> None:
    """Run every preset with ranges, exact causes and what matters most."""
    snapshot, registry = open_data(data)
    listed = []
    for preset in read_presets():
        try:
            scenario = changed(
                read_scenario(PRESETS / f"{preset.name}.yaml", snapshot.meta), runs, None
            )
        except ScenarioError as error:
            # Made-up data may lack the occupations a preset is about. Real data may not.
            if not snapshot.meta.placeholder:
                raise stop(f"{preset.name} can't be run: {error}") from error
            say(f"left out {preset.name}: {error}")
            continue
        orders = list(every_order())
        description, values = run_scenario(
            snapshot, registry, scenario, orders, processes, check_noise=True
        )
        write(out / preset.name, description, values)
        listed.append(preset.model_dump(mode="json") | {"label": scenario.label})
        say(f"ready    {preset.name}")
        for name, share in description["noise"].items():
            if share >= LARGEST_NOISE:
                say(
                    f"noisy    {preset.name}: chance alone moves {name} by {share:.0%} of its range"
                )
    (out / "index.json").write_text(json.dumps(listed, indent=1) + "\n")


@app.command()
def example(
    out: Annotated[Path, typer.Option(help="Folder to write it to.")] = ROOT / "data" / "example",
    copies: Annotated[int, typer.Option(min=1, help="Records for each household.")] = 75,
) -> None:
    """Write a small made-up economy to try the model on. Its numbers mean nothing."""
    from tools.example import save_example

    save_example(out, copies)
    say(f"wrote    {out}")


# --- checks ---


def _report(name: str, problems: list[str], as_json: bool) -> None:
    """Print what is wrong and leave with 1 if anything is."""
    if as_json:
        say(json.dumps({"check": name, "passed": not problems, "problems": problems}))
    else:
        say("\n".join(problems) if problems else f"{name}: passed")
    if problems:
        raise typer.Exit(1)


@registry_app.command("validate")
def validate_registry(as_json: Json = False) -> None:
    """Check that every parameter rests on data, law, prices, measurement or written reasoning."""
    try:
        registry = load_registry(release.REGISTRY)
    except (ValidationError, ValueError) as error:
        raise stop(f"the registry can't be read: {error}") from error
    _report("registry", release.registry_problems(registry), as_json)


def _check(name: str, text: str, find: Callable[[release.Parts], list[str]]) -> None:
    def command(as_json: Json = False) -> None:
        _report(name, find(release.Parts()), as_json)

    checks_app.command(name, help=text)(command)


_check("reality", "Past events the model is compared with.", release.reality_problems)
_check("heldout", "The survey year kept aside for behaviour.", release.held_out_problems)
_check("anchors", "Jobs where common sense limits what AI can save.", release.anchor_problems)


@release_app.command("build")
def build_release(
    data_version: Annotated[str, typer.Option(help="Version of the base-year data.")],
    trials_version: Annotated[str, typer.Option(help="Version of the AI trials.")],
    behaviour_version: Annotated[str, typer.Option(help="Version of the behaviour measurements.")],
    out: Annotated[Path, typer.Option(help="Folder for the data.")] = release.SNAPSHOT,
) -> None:
    """Put the data for the website together. Refuses if anything is made up or unchecked."""
    try:
        versions = SnapshotVersions(
            data=data_version, trials=trials_version, behaviour=behaviour_version
        )
    except ValidationError as error:
        raise stop(f"a version is missing: {error}") from error
    try:
        release.build(release.Parts(), versions, out)
    except ReleaseError as error:
        say(str(error))
        raise typer.Exit(1) from error
    say(f"wrote    {out}")


# --- the data steps, which have their own commands ---

_ANYTHING = {"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []}


def _steps(name: str, text: str) -> None:
    """Hand everything after `ripple <name>` to that part's own command."""

    def command(context: typer.Context) -> None:
        from importlib import import_module

        found = import_module(f"{name}.__main__" if name != "data" else "pipeline.__main__")
        raise typer.Exit(found.main(context.args))

    app.command(name, help=text, context_settings=_ANYTHING)(command)


_steps("data", "Download, read and build the base-year data: try `ripple data --help`.")
_steps("trials", "Measure how much time AI saves: try `ripple trials --help`.")
_steps("behaviour", "What households and companies do: try `ripple behaviour --help`.")


def start() -> None:
    """Where the installed command begins."""
    sys.exit(app())
