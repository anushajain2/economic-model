"use client";

/** The same results seen by people, companies and the government. */

import { useMemo, useState } from "react";
import { BarChart, LineChart, type Bar } from "./charts";
import { Num } from "./Num";
import { quarterLabel } from "@/lib/format";
import { useRipple, type Run } from "@/lib/store";

const TABS = ["People", "Companies", "Government"] as const;
const MOST_ROWS = 12;

export function Lenses({ run }: { run: Run }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("People");
  const move = (event: React.KeyboardEvent) => {
    const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    const next = TABS[(TABS.indexOf(tab) + step + TABS.length) % TABS.length]!;
    setTab(next);
    document.getElementById(`tab-${next}`)?.focus();
  };
  return (
    <section>
      <div role="tablist" aria-label="Who to look at" className="flex gap-2" onKeyDown={move}>
        {TABS.map((name) => (
          <button key={name} id={`tab-${name}`} type="button" role="tab" aria-selected={tab === name} aria-controls="lens" tabIndex={tab === name ? 0 : -1} className="button grow sm:grow-0" onClick={() => setTab(name)}>
            {name}
          </button>
        ))}
      </div>
      <div id="lens" role="tabpanel" aria-labelledby={`tab-${tab}`} className="mt-3 grid gap-3 lg:grid-cols-2">
        {tab === "People" && <People run={run} />}
        {tab === "Companies" && <Companies run={run} />}
        {tab === "Government" && <Government run={run} />}
      </div>
    </section>
  );
}

function useBars(run: Run, family: string, view: "diff" | "scenario" = "diff"): Bar[] {
  const quarter = useRipple((state) => state.quarter);
  return useMemo(
    () =>
      run.values.members(family).map((id) => {
        const range = view === "diff" ? run.values.range(id, quarter) : null;
        return { id, label: capital(run.values.name(id)), value: run.values.value(id, view, quarter) ?? 0, low: range?.[0] ?? null, high: range?.[1] ?? null };
      }),
    [run, family, quarter, view],
  );
}

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

function People({ run }: { run: Run }) {
  const income = useBars(run, "income.real.fifth");
  const paths = useBars(run, "displaced.paths", "scenario").sort((a, b) => b.value - a.value);
  const best = [...income].sort((a, b) => b.value - a.value)[0]!;
  const worst = [...income].sort((a, b) => a.value - b.value)[0]!;
  return (
    <>
      <BarChart
        title="Income after prices, by income group"
        summary={<>The change a quarter for an average household in each fifth. Best off: {best.label.toLowerCase()}. Worst off: {worst.label.toLowerCase()}.</>}
        unit="dollars per quarter"
        bars={income}
        signed
        note="The thin line is the likely range. Interest rates stay as they are, which a central bank might not allow."
      />
      <BarChart
        title="What people who were laid off are doing"
        summary={paths.some((one) => one.value > 0) ? <>The most common: {paths[0]!.label.toLowerCase()}.</> : "Nobody has been laid off yet."}
        unit="count"
        bars={paths}
        note="Everyone laid off since the start, for any reason."
      />
      <Occupations run={run} />
    </>
  );
}

function Occupations({ run }: { run: Run }) {
  const [wanted, setWanted] = useState("");
  const quarter = useRipple((state) => state.quarter);
  const ids = useMemo(() => {
    const size = (id: string) => Math.abs(run.values.value(id, "diff", quarter) ?? 0);
    return run.values.members("employment.occupation").sort((a, b) => size(b) - size(a));
  }, [run, quarter]);
  const found = ids.filter((id) => run.values.name(id).toLowerCase().includes(wanted.trim().toLowerCase())).slice(0, MOST_ROWS);
  return (
    <section className="card lg:col-span-2">
      <h3>Jobs by occupation</h3>
      <label className="mt-2 block text-sm">
        Find an occupation
        <input className="field mt-1" type="search" value={wanted} onChange={(event) => setWanted(event.target.value)} />
      </label>
      <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Jobs by occupation, as a table">
        <table className="data-table">
          <thead>
            <tr><th scope="col">Occupation</th><th scope="col" className="right">Jobs without changes</th><th scope="col" className="right">Difference</th><th scope="col" className="right">Likely range</th></tr>
          </thead>
          <tbody>
            {found.map((id) => {
              const range = run.values.range(id, quarter);
              return (
                <tr key={id}>
                  <th scope="row">{run.values.name(id)}</th>
                  <td className="right"><Num id={id} view="baseline" /></td>
                  <td className="right"><Num id={id} /></td>
                  <td className="right">{range && <><Num id={id} value={range[0]} figures={2} /> to <Num id={id} value={range[1]} figures={2} /></>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-sm text-ink-2">New kinds of work are added only if the scenario says so. Physical robots aren&apos;t in the model.</p>
    </section>
  );
}

const COLUMNS = [
  { family: "adoption.industry", label: "Using AI", view: "scenario" },
  { family: "savings.industry", label: "What AI saves", view: "diff" },
  { family: "prices.industry", label: "Price", view: "diff" },
  { family: "profits.industry", label: "Profit", view: "diff" },
  { family: "employment.industry", label: "Jobs", view: "diff" },
] as const;

function Companies({ run }: { run: Run }) {
  const quarter = useRipple((state) => state.quarter);
  const rows = useMemo(() => {
    const codes = run.values.members("savings.industry").map((id) => id.slice("savings.industry.".length));
    const size = (code: string) => run.values.value(`savings.industry.${code}`, "diff", quarter) ?? 0;
    return codes.sort((a, b) => size(b) - size(a));
  }, [run, quarter]);
  const largest = Object.fromEntries(
    COLUMNS.map(({ family, view }) => [family, Math.max(...rows.map((code) => Math.abs(run.values.value(`${family}.${code}`, view, quarter) ?? 0)), Number.MIN_VALUE)]),
  );
  const profits = useBars(run, "profits.industry").sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, MOST_ROWS);
  return (
    <>
      <section className="card lg:col-span-2">
        <h3>Industry by industry</h3>
        <p className="mt-1 text-sm text-ink-2">Darker cells are larger in their column. Blue is a rise and red is a fall.</p>
        <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Industry by industry, as a table">
          <table className="data-table">
            <thead>
              <tr><th scope="col">Industry</th>{COLUMNS.map((one) => <th key={one.family} scope="col" className="right">{one.label}</th>)}</tr>
            </thead>
            <tbody>
              {rows.map((code) => (
                <tr key={code}>
                  <th scope="row">{run.values.name(`savings.industry.${code}`)}</th>
                  {COLUMNS.map(({ family, view }) => {
                    const value = run.values.value(`${family}.${code}`, view, quarter) ?? 0;
                    const strength = Math.round((Math.abs(value) / largest[family]!) * 35);
                    return (
                      <td key={family} className="right" style={{ background: `color-mix(in oklab, var(${value < 0 ? "--down" : "--up"}) ${strength}%, transparent)` }}>
                        <Num id={`${family}.${code}`} view={view} />
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <BarChart
        title="Change in profit"
        summary="The change a quarter, before tax on profit. The biggest changes come first."
        unit="dollars per quarter"
        bars={profits}
        signed
        note="Profit also moves because customers spend more or less, not only because of AI."
      />
      <JobsDecided run={run} />
    </>
  );
}

const DECISIONS = [
  { family: "layoffs.ai.industry", label: "Jobs cut" },
  { family: "freeze.industry", label: "Jobs left empty" },
  { family: "redeploy.industry", label: "People moved to other work" },
];

/** What happened to the jobs whose work AI took on, added up since the start. */
function JobsDecided({ run }: { run: Run }) {
  const quarter = useRipple((state) => state.quarter);
  const bars = DECISIONS.map(({ family, label }) => {
    const total = run.values.members(family).reduce((sum, id) => sum + run.values.series(id, "diff").slice(0, quarter + 1).reduce((a, b) => a + b, 0), 0);
    return { id: `${family}.*`, label, value: total };
  });
  const most = [...bars].sort((a, b) => b.value - a.value)[0]!;
  return (
    <BarChart
      title="What companies did with freed jobs"
      summary={<>Added up since the start. The most common: {most.label.toLowerCase()}.</>}
      unit="count"
      bars={bars}
    />
  );
}

const REVENUE = [
  { id: "taxes.total", label: "Taxes on households" },
  { id: "taxes.corporate.total", label: "Tax on profit" },
  { id: "taxes.production.total", label: "Taxes on production" },
  { id: "taxes.ai.total", label: "Tax on AI use" },
  { id: "benefits.total", label: "Benefits paid" },
  { id: "payments.total", label: "Policy payments" },
  { id: "wage_subsidy.total", label: "Wage subsidies" },
];

function Government({ run }: { run: Run }) {
  const quarter = useRipple((state) => state.quarter);
  const quarters = Array.from({ length: run.values.quarters }, (_, one) => quarterLabel(run.scenario.start, one));
  const bars = REVENUE.map((one) => ({ ...one, value: run.values.value(one.id, "diff", quarter) ?? 0 })).filter((one) => one.value !== 0);
  const deficit = run.values.series("government.deficit.total", "diff");
  return (
    <>
      <BarChart title="Change in taxes and payments" summary="Each is the change a quarter, compared with no changes." unit="dollars per quarter" bars={bars} signed />
      <LineChart
        title="Deficit"
        summary={deficit.at(-1)! < 0 ? "The government ends up borrowing less each quarter." : "The government ends up borrowing more each quarter."}
        unit="dollars per quarter"
        quarters={quarters}
        signed
        lines={[{ id: "government.deficit.total", label: "Change in the deficit", values: deficit, color: "var(--series-1)" }]}
        note="Interest on government debt isn't included, because interest rates are outside the model."
      />
      <LineChart
        title="Unemployment rate"
        summary={<>At this point <Num id="unemployment.rate" view="scenario" />, against <Num id="unemployment.rate" view="baseline" /> without the changes.</>}
        unit="fraction"
        quarters={quarters}
        lines={[
          { id: "unemployment.rate", label: "With the changes", values: run.values.series("unemployment.rate", "scenario"), color: "var(--series-1)" },
          { id: "unemployment.rate", label: "Without them", values: run.values.series("unemployment.rate", "baseline"), color: "var(--series-2)" },
        ]}
      />
    </>
  );
}
