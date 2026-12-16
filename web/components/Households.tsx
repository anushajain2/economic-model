"use client";

import { useState } from "react";
import { LineChart } from "./charts";
import { Num } from "./Num";
import { ScenarioPicker } from "./ScenarioPicker";
import { Status } from "./ScenarioBuilder";
import { MadeUp } from "./Shell";
import { record } from "@/lib/analytics";
import { hasPolicies } from "@/lib/controls";
import { quarterLabel } from "@/lib/format";
import { useOpened } from "@/lib/opened";
import { NO_POLICY, settings } from "@/lib/scenario";
import { useRipple } from "@/lib/store";
import type { HouseholdPath, Scenario, Similar, Site } from "@/lib/types";

const DETAILS = [
  { name: "kind", label: "Who lives there" },
  { name: "youngest_child", label: "Age of the youngest child" },
  { name: "tenure", label: "Home" },
  { name: "occupation_group", label: "Main earner's kind of work" },
  { name: "income_fifth", label: "Income" },
  { name: "cushion", label: "Savings, in months of fixed costs" },
  { name: "area", label: "Area" },
  { name: "state", label: "State" },
] as const;
type Detail = (typeof DETAILS)[number]["name"];

const choices = (site: Site, name: Detail): string[] =>
  name === "occupation_group" || name === "state" ? site.keys[name]!.map((one) => one.label) : site.profile[name];
const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

interface Found {
  scenario: Scenario;
  similar: Similar;
  without: Similar | null;
}

export function Households() {
  useOpened();
  const { site, run, whenReady } = useRipple();
  const [profile, setProfile] = useState<Partial<Record<Detail, number | undefined>>>({});
  const [found, setFound] = useState<Found | null>(null);
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  const search = async (scenario: Scenario) => {
    setState("busy");
    record("household_view");
    try {
      const engine = await whenReady();
      const similar = await engine.similar(scenario, profile as Record<string, number>);
      const without = hasPolicies(scenario) ? await engine.similar({ ...scenario, policy: NO_POLICY }, profile as Record<string, number>) : null;
      setFound({ scenario, similar, without });
      setState("idle");
    } catch {
      setState("failed");
    }
  };
  const current = found && run && settings(found.scenario) === settings(run.scenario) ? found : null;
  return (
    <>
      <MadeUp />
      <h1>Households like yours</h1>
      <p className="mt-3 max-w-2xl text-ink-2">Describe a household. Ripple finds simulated ones like it and shows what they go through. Nothing you choose leaves this page.</p>
      {site && (
        <form className="card mt-6 space-y-4" onSubmit={(event) => { event.preventDefault(); if (run) void search(run.scenario); }}>
          <ScenarioPicker />
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {DETAILS.map(({ name, label }) => (
              <label key={name} className="block text-sm">
                {label}
                <select
                  className="field mt-1"
                  name={name}
                  value={profile[name] ?? ""}
                  onChange={(event) => {
                    const { value } = event.target;
                    setProfile({ ...profile, [name]: value === "" ? undefined : Number(value) });
                    setFound(null);
                  }}
                >
                  <option value="">Any</option>
                  {choices(site, name).map((one, place) => <option key={one} value={place}>{capital(one)}</option>)}
                </select>
              </label>
            ))}
          </div>
          <button type="submit" className="button button-main" disabled={state === "busy" || !run}>{state === "busy" ? "Looking…" : "Show households like this"}</button>
          {state === "failed" && <p role="alert" className="text-sm">This can&apos;t be worked out in this browser.</p>}
        </form>
      )}
      <div className="mt-4 space-y-4">
        {state === "busy" && <Status />}
        {current && site && <Answer key={JSON.stringify(profile)} found={current} site={site} />}
      </div>
    </>
  );
}

const HERE = "for households like these";

function Answer({ found: { scenario, similar, without }, site }: { found: Found; site: Site }) {
  const last = similar.income_change.length - 1;
  const quarters = similar.income_change.map((_, quarter) => quarterLabel(scenario.start, quarter));
  const paths = Object.entries(similar.paths).filter(([, share]) => share > 0).sort(([, a], [, b]) => b - a);
  const pathName = (code: string) => site.keys.path!.find((one) => one.code === code)!.label;
  const dollars = "dollars per month";
  const label = (name: string) => DETAILS.find((one) => one.name === name)?.label.toLowerCase() ?? name;
  return (
    <section className="space-y-4" data-answer="households">
      <p className="text-sm">
        This rests on <Num id="data.households.hh_weight" value={similar.households} unit="count" view="scenario" /> simulated households, which stand for <Num id="data.households.hh_weight" value={similar.stands_for} unit="count" view="scenario" /> real ones.
        {similar.ignored.length > 0 && ` Too few matched everything, so these details were left out: ${similar.ignored.map(label).join(", ")}.`}
      </p>
      <div className="grid gap-4 md:grid-cols-2">
        <section className="card">
          <h3>A typical budget</h3>
          <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-4 gap-y-2 text-sm">
            <dt>Costs that can&apos;t be cut quickly, such as housing and loans</dt>
            <dd className="text-right"><Num id="data.households.hh_housing_cost" value={similar.fixed_costs} unit={dollars} view="scenario" per /></dd>
            <dt>Costs that can</dt>
            <dd className="text-right"><Num id="data.households.hh_flexible_budget" value={similar.flexible_spending} unit={dollars} view="scenario" per /></dd>
          </dl>
        </section>
        <section className="card">
          <h3>If the main earner loses their job</h3>
          <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-4 gap-y-2 text-sm">
            <dt>Months of fixed costs that savings cover</dt>
            <dd className="text-right">{similar.months_of_savings === null ? "No fixed costs" : <Num id="data.households.hh_liquid_savings" value={similar.months_of_savings} unit={null} view="scenario" />}</dd>
            <dt>Unemployment benefit, under their state&apos;s rules</dt>
            <dd className="text-right"><Num id="data.rules.ui_share" value={similar.weekly_benefit} unit="dollars per week" view="scenario" per /></dd>
            <dt>For at most</dt>
            <dd className="text-right"><Num id="data.rules.ui_weeks" value={similar.benefit_weeks} unit="weeks" view="scenario" /></dd>
          </dl>
        </section>
      </div>
      <section className="card">
        <h3>Main earners who were laid off</h3>
        <p className="mt-1 text-sm">
          <Num id="displaced.paths.*" value={similar.laid_off_share} unit="fraction" view="scenario" /> of main earners like these were laid off at some point, for any reason.
          {paths.length > 0 ? " By the end they are:" : ""}
        </p>
        <ul className="mt-2 space-y-1 text-sm">
          {paths.map(([code, share]) => (
            <li key={code} className="flex justify-between gap-3"><span>{capital(pathName(code))}</span><Num id={`displaced.paths.${code}`} value={share} unit="fraction" view="scenario" note={HERE} /></li>
          ))}
        </ul>
      </section>
      <LineChart
        title="Income and spending"
        summary={
          <>
            Compared with no changes, income ends up <Num id="income.disposable.total" quarter={last} value={similar.income_change[last]!} unit="index, base year = 1" change note={HERE} /> different.
            {without && <> Without the policies it would be <Num id="income.disposable.total" quarter={last} value={without.income_change[last]!} unit="index, base year = 1" change note="without the policies" />.</>}
          </>
        }
        unit="fraction"
        signed
        quarters={quarters}
        lines={[
          { id: "income.disposable.total", label: "Income", values: similar.income_change, color: "var(--series-1)" },
          { id: "spending.total", label: "Spending", values: similar.spending_change, color: "var(--series-2)" },
        ]}
        note="Before counting changes in prices. Households plan ahead with written reasoning, which the panel behind each number shows."
      />
      <Follow scenario={scenario} household={similar.example} site={site} />
    </section>
  );
}

const STATUSES = ["Working", "Looking for work", "Retraining", "Gig or part-time work", "Not looking for work", "Retired"];

function Follow({ scenario, household, site }: { scenario: Scenario; household: number; site: Site }) {
  const whenReady = useRipple((state) => state.whenReady);
  const [path, setPath] = useState<HouseholdPath | "busy" | "failed" | null>(null);
  if (path === null || path === "busy" || path === "failed") {
    return (
      <section className="card flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm">{path === "failed" ? "This can't be worked out in this browser." : "See one of these households, quarter by quarter."}</p>
        <button type="button" className="button" disabled={path === "busy"} onClick={() => { setPath("busy"); void whenReady().then((engine) => engine.follow(scenario, household)).then(setPath, () => setPath("failed")); }}>
          {path === "busy" ? "Following…" : "Follow one household"}
        </button>
      </section>
    );
  }
  const total = (parts: Record<string, number> | number[]) => Object.values(parts).reduce((a, b) => a + b, 0);
  return (
    <section className="card" data-answer="follow">
      <h3>One household, quarter by quarter</h3>
      <p className="mt-1 text-sm text-ink-2">A simulated household with typical pay for its group. Nobody real is behind it.</p>
      <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="One household, quarter by quarter, as a table">
        <table className="data-table">
          <thead><tr><th scope="col">Quarter</th><th scope="col">What the adults do</th><th scope="col" className="right">Income before tax</th><th scope="col" className="right">Spending</th><th scope="col" className="right">Savings</th></tr></thead>
          <tbody>
            {path.scenario.map((one, quarter) => {
              const usual = path.baseline[quarter]!;
              const money = { unit: "dollars per quarter", quarter, view: "scenario", note: "for this one household" } as const;
              return (
                <tr key={one.quarter}>
                  <th scope="row" className="whitespace-nowrap">{quarterLabel(scenario.start, one.quarter)}</th>
                  <td>
                    {one.adults.map((adult, place) => (
                      <span key={place} className="block">
                        {STATUSES[adult.status]}{adult.status === 0 && adult.occupation >= 0 ? `: ${site.keys.occupation![adult.occupation]!.label}` : ""}
                        {adult.status !== usual.adults[place]!.status && <strong> (without the changes: {STATUSES[usual.adults[place]!.status]!.toLowerCase()})</strong>}
                      </span>
                    ))}
                  </td>
                  <td className="right"><Num id="income.private.total" {...money} value={total(one.income)} /></td>
                  <td className="right"><Num id="spending.total" {...money} value={total(one.spending)} /></td>
                  <td className="right"><Num id="balances.households_savings" {...money} unit="dollars" value={one.savings} /></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
