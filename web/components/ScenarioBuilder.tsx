"use client";

/** The controls, from one slider to every assumption. Nothing here needs the engine to show. */

import { useState, type ReactNode } from "react";
import { Num } from "./Num";
import { Slider } from "./Slider";
import { liveFeatures, parseScenario, type Parsed } from "@/lib/api";
import {
  apply, dropOverride, FREED, highestRise, SAVED, setAi, setBehaviour, setCompanyShare, setOverride, setPolicy, setUse,
} from "@/lib/controls";
import { settings } from "@/lib/scenario";
import { useRipple } from "@/lib/store";
import type { CompanyShares, Scenario, Site } from "@/lib/types";
import { BEHAVIOURS, USES } from "@/lib/words";

const SPEEDS = [
  { years: 3, label: "Three years" },
  { years: 5, label: "Five years" },
  { years: 8, label: "Eight years" },
];
const FIRST_TAX_RISE = { relative: 0.2, points: 0.05 };
const FIRST_AI_TAX = 0.1;
const FIRST_BENEFIT_RISE = 1.25;
const HIGHEST_AI_TAX = 0.5;

export function ScenarioBuilder() {
  const { site, scenario, set, prepare } = useRipple();
  if (!site || !scenario) return <p className="card">Loading the controls…</p>;
  const change = (make: (one: Scenario) => Scenario) => set(make);
  return (
    <div className="space-y-4" onPointerEnter={prepare} onFocus={prepare}>
      <Presets site={site} />
      <Status />
      {liveFeatures && <Describe />}
      <Group title="How far and how fast">
        <Slider
          label="How far AI spreads"
          id="scenario.ai.spread"
          value={scenario.ai.spread}
          marks={["No further than today", "Everywhere it can"]}
          help="A share of the work that today's AI could realistically do at companies."
          onChange={(spread) => change((one) => setAi(one, { spread }))}
        />
        <Choice
          legend="How many years that takes"
          options={SPEEDS.map(({ years, label }) => ({ value: String(years), label }))}
          value={String(scenario.ai.years_to_peak)}
          onChange={(years) => change((one) => setAi(one, { years_to_peak: Number(years) }))}
        />
      </Group>
      <Group title="What companies do with the savings">
        <div className="space-y-2" role="radiogroup" aria-label="What companies do with the savings">
          {BEHAVIOURS.map(({ value, label, about }) => (
            <label key={value} className="flex min-h-11 cursor-pointer items-start gap-3 rounded-lg border border-line p-3 has-checked:border-accent has-checked:bg-accent-soft">
              <input type="radio" name="behaviour" className="mt-1 accent-[var(--accent)]" checked={scenario.companies.behaviour === value} onChange={() => change((one) => setBehaviour(one, value))} />
              <span><span className="block text-sm font-semibold">{label}</span><span className="block text-sm text-ink-2">{about}</span></span>
            </label>
          ))}
        </div>
      </Group>
      <Policies site={site} scenario={scenario} />
      <details className="card">
        <summary className="cursor-pointer font-semibold">More assumptions</summary>
        <div className="mt-4 space-y-5"><Advanced site={site} scenario={scenario} /></div>
      </details>
    </div>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="card space-y-4">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function Choice({ legend, options, value, onChange }: { legend: string; options: { value: string; label: string }[]; value: string; onChange: (value: string) => void }) {
  return (
    <fieldset>
      <legend className="text-sm">{legend}</legend>
      <div className="mt-2 flex gap-2">
        {options.map((one) => (
          <button key={one.value} type="button" className="button grow px-2 text-sm" aria-pressed={one.value === value} onClick={() => onChange(one.value)}>{one.label}</button>
        ))}
      </div>
    </fieldset>
  );
}

function Presets({ site }: { site: Site }) {
  const { scenario, show } = useRipple();
  const now = site.presets.find((one) => one.name === scenario?.scenario);
  return (
    <section className="card">
      <label className="block font-semibold" htmlFor="preset">Start from a question</label>
      <select id="preset" className="field mt-2" value={now?.name ?? ""} onChange={(event) => void show(event.target.value)}>
        {!now && <option value="" disabled>Your own scenario</option>}
        {site.presets.map((one) => <option key={one.name} value={one.name}>{one.label}</option>)}
      </select>
      {now && <p className="mt-2 text-sm text-ink-2">{now.question}</p>}
    </section>
  );
}

/** What the engine is doing. Presets never need it. */
export function Status() {
  const { engine, progress, problem, small, run, scenario } = useRipple();
  let text = "";
  if (engine === "outdated") text = "A newer version of this page is available. Reload to use it.";
  else if (engine === "failed") text = "The simulator can't start in this browser. The ready-made questions still work.";
  else if (problem) text = `This scenario can't be run: ${problem}`;
  else if (engine === "loading") text = "Preparing the simulator…";
  else if (progress !== null) {
    const shown = run && scenario && settings(run.scenario) === settings(scenario);
    text = shown ? "Working out the likely range…" : "Running your scenario…";
  }
  if (!text && !(small && !run?.preset)) return <div role="status" className="sr-only" />;
  return (
    <div role="status" className="card text-sm">
      {text && <p>{text}</p>}
      {progress !== null && <progress className="mt-2 h-2 w-full accent-[var(--accent)]" value={progress} aria-label="Runs finished" />}
      {engine === "outdated" && <button type="button" className="button mt-2" onClick={() => location.reload()}>Reload</button>}
      {small && !run?.preset && <p className="text-ink-2">This device has little memory, so your own scenarios use fewer simulated households and are rougher.</p>}
    </div>
  );
}

// --- policies ---

function Card({ title, about, on, toggle, children }: { title: string; about: string; on: boolean; toggle: (on: boolean) => void; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-line p-3">
      <label className="flex min-h-8 cursor-pointer items-start gap-3">
        <input type="checkbox" className="mt-1 size-4 accent-[var(--accent)]" checked={on} onChange={(event) => toggle(event.target.checked)} />
        <span><span className="block text-sm font-semibold">{title}</span><span className="block text-sm text-ink-2">{about}</span></span>
      </label>
      {on && <div className="mt-3 space-y-3">{children}</div>}
    </div>
  );
}

function Policies({ site, scenario }: { site: Site; scenario: Scenario }) {
  const set = useRipple((state) => state.set);
  const { corporate_tax: tax, ai_usage_tax: onAi, revenue_use: uses, unemployment_benefits: benefits } = scenario.policy;
  const rate = site.registry.find((one) => one.id === "tax.corporate_rate")!.value;
  const most = (mode: "relative" | "points") => highestRise(mode, rate, site.limits.highestCorporateTax);
  const [lowest, highest] = site.limits.benefitScale;
  const stronger = benefits.formula_scale !== 1 || benefits.max_weeks_scale !== 1;
  return (
    <Group title="What the government does">
      <Card
        title="Raise the corporate tax"
        about="Companies pay more tax on their profit."
        on={tax.change > 0}
        toggle={(on) => set((one) => setPolicy(one, { corporate_tax: { mode: "relative", change: on ? FIRST_TAX_RISE.relative : 0 } }))}
      >
        <Choice
          legend="How the rise is counted"
          options={[{ value: "relative", label: "Part of today's rate" }, { value: "points", label: "Points on top" }]}
          value={tax.mode}
          onChange={(mode) => {
            const next = mode as "relative" | "points";
            set((one) => setPolicy(one, { corporate_tax: { mode: next, change: FIRST_TAX_RISE[next] } }));
          }}
        />
        <Slider
          label={tax.mode === "relative" ? "Rise, as a part of today's rate" : "Rise, in points"}
          id="scenario.policy.corporate_tax"
          value={tax.change}
          min={0.01}
          max={most(tax.mode)}
          step={0.01}
          onChange={(change) => set((one) => setPolicy(one, { corporate_tax: { ...tax, change } }))}
        />
        <p className="text-sm text-ink-2">
          The rate goes from <Rate value={rate} /> to <Rate value={tax.mode === "relative" ? rate * (1 + tax.change) : rate + tax.change} />.
        </p>
      </Card>
      <Card
        title="Tax AI use"
        about="A tax on what companies spend on AI."
        on={onAi > 0}
        toggle={(on) => set((one) => setPolicy(one, { ai_usage_tax: on ? FIRST_AI_TAX : 0 }))}
      >
        <Slider label="Tax on AI spending" id="scenario.policy.ai_usage_tax" value={onAi} min={0.01} max={HIGHEST_AI_TAX} step={0.01} onChange={(value) => set((one) => setPolicy(one, { ai_usage_tax: value }))} />
      </Card>
      {(tax.change > 0 || onAi > 0) && (
        <fieldset className="rounded-lg border border-line p-3">
          <legend className="px-1 text-sm font-semibold">Where that money goes</legend>
          <div className="space-y-2">
            {USES.map(({ value, label }) => (
              <Slider key={value} label={label} id="scenario.policy.revenue_use" value={uses[value]} onChange={(share) => set((one) => setUse(one, value, share))} />
            ))}
          </div>
        </fieldset>
      )}
      <Card
        title="Change unemployment benefits"
        about="Compared with what each state pays today."
        on={stronger}
        toggle={(on) => set((one) => setPolicy(one, { unemployment_benefits: { formula_scale: on ? FIRST_BENEFIT_RISE : 1, max_weeks_scale: 1 } }))}
      >
        <Slider label="Weekly amount" id="scenario.policy.unemployment_benefits" value={benefits.formula_scale} min={lowest} max={highest} onChange={(value) => set((one) => setPolicy(one, { unemployment_benefits: { ...benefits, formula_scale: value } }))} />
        <Slider label="How long they last" id="scenario.policy.unemployment_benefits" value={benefits.max_weeks_scale} min={lowest} max={highest} onChange={(value) => set((one) => setPolicy(one, { unemployment_benefits: { ...benefits, max_weeks_scale: value } }))} />
      </Card>
    </Group>
  );
}

const Rate = ({ value }: { value: number }) => <Num id="parameter.tax.corporate_rate" value={value} unit="fraction" view="scenario" />;

// --- more assumptions ---

const FREED_LABELS: Partial<Record<keyof CompanyShares, string>> = {
  layoffs: "Lay people off", freezes: "Don't replace people who leave", redeployment: "Move people to other work",
};
const SAVED_LABELS: Partial<Record<keyof CompanyShares, string>> = { prices: "Lower prices", raises: "Raises", investment: "Investment" };

function Advanced({ site, scenario }: { site: Site; scenario: Scenario }) {
  const set = useRipple((state) => state.set);
  const { ai, companies } = scenario;
  const [cheapest, dearest] = site.limits.aiCostScale;
  const own = companies.behaviour === "custom" ? companies.custom : null;
  return (
    <>
      <Choice
        legend="Which AI abilities count"
        options={[{ value: "tested_and_reasoned", label: "Tested and reasoned" }, { value: "tested_only", label: "Tested only" }]}
        value={ai.evidence}
        onChange={(evidence) => set((one) => setAi(one, { evidence: evidence as typeof ai.evidence }))}
      />
      <Slider label="What AI costs, compared with today" id="scenario.ai.ai_cost_scale" value={ai.ai_cost_scale} min={cheapest} max={dearest} onChange={(value) => set((one) => setAi(one, { ai_cost_scale: value }))} />
      <Slider
        label="New kinds of jobs for each job AI ends"
        id="scenario.new_work_per_job_automated"
        value={scenario.new_work_per_job_automated}
        unit={null}
        help="Nobody can measure this in advance, so it starts at none."
        onChange={(value) => set((one) => ({ ...one, new_work_per_job_automated: value }))}
      />
      <div className="space-y-2">
        <label className="flex min-h-8 items-center gap-3 text-sm">
          <input type="checkbox" className="size-4 accent-[var(--accent)]" checked={own !== null} onChange={(event) => set((one) => setBehaviour(one, event.target.checked ? "custom" : "reasoned_default"))} />
          Set what companies do myself, the same for every industry
        </label>
        {own && (
          <>
            <p className="text-sm font-semibold">When AI frees up someone&apos;s job</p>
            {FREED.map((key) => <Slider key={key} label={FREED_LABELS[key]!} id="scenario.companies" value={own[key]} onChange={(value) => set((one) => setCompanyShare(one, key, value))} />)}
            <p className="text-sm font-semibold">With the money saved</p>
            {SAVED.map((key) => <Slider key={key} label={SAVED_LABELS[key]!} id="scenario.companies" value={own[key]} onChange={(value) => set((one) => setCompanyShare(one, key, value))} />)}
            <p className="text-sm text-ink-2">Whatever is left over stays as profit.</p>
          </>
        )}
      </div>
      <Overrides site={site} scenario={scenario} />
    </>
  );
}

function Overrides({ site, scenario }: { site: Site; scenario: Scenario }) {
  const set = useRipple((state) => state.set);
  const { overrides, years_to_peak } = scenario.ai;
  const label = (kind: "occupation" | "industry", code: string) => site.keys[kind]!.find((one) => one.code === code)?.label ?? code;
  const used = new Set(overrides.map((one) => one.occupation ?? one.industry));
  return (
    <div className="space-y-3">
      <label className="block text-sm">
        Give one occupation or industry its own speed
        <select
          className="field mt-1"
          value=""
          onChange={(event) => {
            const [kind, code] = event.target.value.split("|") as ["occupation" | "industry", string];
            set((one) => setOverride(one, { occupation: null, industry: null, [kind]: code, spread: 1, years_to_peak }));
          }}
        >
          <option value="" disabled>Choose…</option>
          {(["occupation", "industry"] as const).map((kind) => (
            <optgroup key={kind} label={kind === "occupation" ? "Occupations" : "Industries"}>
              {site.keys[kind]!.filter((one) => !used.has(one.code)).map((one) => <option key={one.code} value={`${kind}|${one.code}`}>{one.label}</option>)}
            </optgroup>
          ))}
        </select>
      </label>
      {overrides.map((one) => (
        <fieldset key={one.occupation ?? one.industry} className="space-y-2 rounded-lg border border-line p-3">
          <legend className="px-1 text-sm font-semibold">{one.occupation ? label("occupation", one.occupation) : label("industry", one.industry!)}</legend>
          <Slider label="How far AI spreads here" id="scenario.ai.overrides" value={one.spread} onChange={(spread) => set((all) => setOverride(all, { ...one, spread }))} />
          <Slider label="Years it takes" id="scenario.ai.overrides" unit={null} min={site.limits.yearsToPeak[0]} max={site.limits.yearsToPeak[1]} step={0.5} value={one.years_to_peak} onChange={(years) => set((all) => setOverride(all, { ...one, years_to_peak: years }))} />
          <button type="button" className="link text-sm" onClick={() => set((all) => dropOverride(all, one))}>Remove</button>
        </fieldset>
      ))}
    </div>
  );
}

// --- in words ---

const MOST_LETTERS = 1000;

function Describe() {
  const set = useRipple((state) => state.set);
  const [text, setText] = useState("");
  const [found, setFound] = useState<Parsed | "nothing" | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <form
      className="card space-y-3"
      onSubmit={(event) => {
        event.preventDefault();
        setBusy(true);
        void parseScenario(text).then((answer) => {
          setFound(answer ?? "nothing");
          setBusy(false);
        });
      }}
    >
      <label className="block font-semibold" htmlFor="describe">Or describe a what-if</label>
      <textarea id="describe" className="field py-2" rows={3} maxLength={MOST_LETTERS} value={text} onChange={(event) => setText(event.target.value)} />
      <button type="submit" className="button" disabled={busy || !text.trim()}>{busy ? "Reading…" : "Turn into settings"}</button>
      {found === "nothing" && <p role="alert" className="text-sm">That couldn&apos;t be turned into settings. Use the controls below instead.</p>}
      {found && found !== "nothing" && (
        <div className="space-y-2 text-sm" role="alert">
          <p className="font-semibold">This would change:</p>
          <ul className="list-disc pl-5">{found.changes.map((one) => <li key={one}>{one}</li>)}</ul>
          {found.unsupported.length > 0 && (
            <>
              <p className="font-semibold">The model can&apos;t do this part:</p>
              <ul className="list-disc pl-5">{found.unsupported.map((one) => <li key={one}>{one}</li>)}</ul>
            </>
          )}
          {found.changes.length > 0 && (
            <button type="button" className="button button-main" onClick={() => { set((one) => apply(one, found.patch)); setFound(null); }}>Use these settings</button>
          )}
        </div>
      )}
    </form>
  );
}
