/** Plain names for settings and codes. */

import type { Parsed } from "./api";
import type { Behaviour, RegistryEntry, RevenueUse, Scenario, TaskStatus } from "./types";
import { formatNumber } from "./format";

export const BEHAVIOURS: { value: Exclude<Behaviour, "custom">; label: string; about: string }[] = [
  { value: "reasoned_default", label: "Mixed", about: "Each industry does what its own finances suggest: some layoffs, some lower prices, some profit." },
  { value: "lean", label: "Lean", about: "Cut staff and keep most of the savings as profit." },
  { value: "grow", label: "Grow", about: "Keep staff on new work and cut prices to win customers." },
  { value: "freeze_hiring", label: "Hiring freeze", about: "Don't replace people who leave, instead of laying people off." },
];

export const USES: { value: keyof RevenueUse; label: string }[] = [
  { value: "equal_payment_per_adult", label: "An equal payment to every adult" },
  { value: "displaced_worker_payment", label: "Payments to people who were laid off" },
  { value: "wage_subsidy", label: "Help with wages for companies" },
  { value: "retraining", label: "Retraining" },
  { value: "deficit_reduction", label: "A lower deficit" },
];

export const BASIS: Record<RegistryEntry["basis"], string> = {
  data: "Source data",
  law: "Law",
  measurement: "Ripple's own measurement",
  reasoning: "Written reasoning",
};

export const STATUS: Record<TaskStatus, string> = {
  tested: "Tested on real work samples",
  reasoned: "Reasoned, not tested",
  physical: "Needs hands or presence",
};

const percent = (share: number) => `${formatNumber(share * 100)}%`;

/** The settings that differ from doing nothing, in plain words. */
export function describe(scenario: Scenario, names: (kind: string, code: string) => string): string[] {
  const { ai, companies, policy, new_work_per_job_automated: newWork } = scenario;
  const uses = USES.filter(({ value }) => policy.revenue_use[value] > 0);
  const raised = policy.corporate_tax.change > 0 || policy.ai_usage_tax > 0;
  const { formula_scale: benefit, max_weeks_scale: weeks } = policy.unemployment_benefits;
  const behaviour = BEHAVIOURS.find(({ value }) => value === companies.behaviour);
  const lines = [
    `AI spreads to ${percent(ai.spread)} of where companies could use it, over ${formatNumber(ai.years_to_peak)} years`,
    ...ai.overrides.map((one) => {
      const name = one.occupation ? names("occupation", one.occupation) : names("industry", one.industry ?? "");
      return `${name}: ${percent(one.spread)}, over ${formatNumber(one.years_to_peak)} years`;
    }),
    `Companies: ${behaviour?.label.toLowerCase() ?? "your own mix"}`,
  ];
  if (ai.evidence === "tested_only") lines.push("Only abilities that were tested count");
  if (ai.ai_cost_scale !== 1) lines.push(`AI costs ${percent(ai.ai_cost_scale)} of what it does today`);
  if (newWork > 0) lines.push(`New jobs for each job AI ends: ${formatNumber(newWork)}`);
  if (policy.corporate_tax.change > 0) {
    const { mode, change } = policy.corporate_tax;
    lines.push(`Corporate tax: ${percent(change)} ${mode === "relative" ? "higher than today" : "added to the rate"}`);
  }
  if (policy.ai_usage_tax > 0) lines.push(`Tax on AI use: ${percent(policy.ai_usage_tax)}`);
  if (raised) {
    const parts = uses.map(({ value, label }) => `${label.toLowerCase()} (${percent(policy.revenue_use[value])})`);
    lines.push(`The money goes to ${parts.join(", ")}`);
  }
  if (benefit !== 1) lines.push(`Unemployment benefits: ${percent(benefit)} of today's amounts`);
  if (weeks !== 1) lines.push(`Unemployment benefits last ${percent(weeks)} as long as today`);
  return lines;
}

type Names = (kind: string, code: string) => string;

/** Every setting that a patch would change, in plain words. */
export function changesIn({ ai, companies, policy, new_work_per_job_automated: newWork }: Parsed["patch"], names: Names): string[] {
  const lines: string[] = [];
  const add = (line: string, given = true) => {
    if (given) lines.push(line);
  };
  if (ai?.spread !== undefined) add(`AI spreads to ${percent(ai.spread)} of where companies could use it`);
  if (ai?.years_to_peak !== undefined) add(`AI takes ${formatNumber(ai.years_to_peak)} years to spread`);
  for (const one of ai?.overrides ?? []) {
    const name = one.occupation ? names("occupation", one.occupation) : names("industry", one.industry ?? "");
    add(`${name}: ${percent(one.spread)}, over ${formatNumber(one.years_to_peak)} years`);
  }
  if (ai?.evidence) add(ai.evidence === "tested_only" ? "Only abilities that were tested count" : "Abilities that weren't tested count too");
  if (ai?.ai_cost_scale !== undefined) add(`AI costs ${percent(ai.ai_cost_scale)} of what it does today`);
  const behaviour = BEHAVIOURS.find(({ value }) => value === companies?.behaviour);
  if (behaviour) add(`Companies: ${behaviour.label.toLowerCase()}. ${behaviour.about}`);
  if (newWork !== undefined) add(`New jobs for each job AI ends: ${formatNumber(newWork)}`);
  if (policy?.corporate_tax) {
    const { mode, change } = policy.corporate_tax;
    add(`Corporate tax: ${percent(change)} ${mode === "relative" ? "higher than today" : "added to the rate"}`);
  }
  if (policy?.ai_usage_tax !== undefined) add(`Tax on AI use: ${percent(policy.ai_usage_tax)}`);
  if (policy?.revenue_use) {
    const uses = policy.revenue_use;
    const parts = USES.filter(({ value }) => uses[value] > 0).map(({ value, label }) => `${label.toLowerCase()} (${percent(uses[value])})`);
    add(`The money goes to ${parts.join(", ")}`);
  }
  if (policy?.unemployment_benefits) {
    const { formula_scale: amount, max_weeks_scale: weeks } = policy.unemployment_benefits;
    add(`Unemployment benefits: ${percent(amount)} of today's amounts`, amount !== 1 || weeks === 1);
    add(`Unemployment benefits last ${percent(weeks)} as long as today`, weeks !== 1);
  }
  return lines;
}
