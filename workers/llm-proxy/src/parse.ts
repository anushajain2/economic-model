/**
 * Turn a what-if in plain words into settings. The model only picks from lists: what the visitor
 * reads is written here, so nothing in a description can put words on the page.
 */

import { z } from "zod";
import { apply } from "../../../web/lib/controls";
import { NO_POLICY } from "../../../web/lib/scenario";
import { changesIn } from "../../../web/lib/words";
import type { Parsed } from "../../../web/lib/api";
import type { RevenueUse } from "../../../web/lib/types";
import { namer, scenarioRules } from "../../shared/scenario";
import type { Checked, Question } from "./ask";
import { settings } from "./settings";

const { keys, limits } = settings;

/** What the model can't do, and the closest thing it can. */
export const TOPICS = {
  interest_rates: "Interest rates stay as they are in this version. The deficit shows what a change costs the government.",
  shorter_working_week: "A shorter working week isn't a setting yet. “Hiring freeze” comes closest: fewer hours without layoffs.",
  minimum_wage: "The minimum wage can't be changed. Money from a tax can help companies with wages instead.",
  other_taxes: "Only the corporate tax and a tax on AI use can be changed.",
  tax_cuts: "Taxes can only be raised in this version.",
  trade_and_immigration: "Trade and immigration rules can't be changed. Trade moves only with prices and spending.",
  other_spending: "The government can only pay for the uses listed under “What the government does”.",
  payments_without_tax: "Payments are paid from a tax on profit or on AI use, so choose one of those too.",
  bans_and_limits_on_ai: "Rules on AI can't be added. A lower “How far AI spreads” has a similar effect.",
  stronger_ai: "Only what today's AI can do is covered, not what it might learn to do.",
  robots: "Physical robots aren't in the model.",
  new_industries: "New industries can't be added. “More assumptions” can add new jobs for those that AI ends.",
  one_company: "Single companies aren't in the model, only whole industries.",
  other_places: "The model covers the United States as a whole. Other countries and single states can't be set.",
  exact_company_choices: "Exact shares for layoffs, prices or raises can be set by hand under “More assumptions”.",
  other_dates: "Every run covers the same five years.",
  beyond_limits: "One of the amounts is beyond what the model covers, so the nearest allowed value is used.",
  something_else: "Part of the description isn't something this model can change.",
} as const;

type Topic = keyof typeof TOPICS;
const topics = Object.keys(TOPICS) as [Topic, ...Topic[]];

const AMOUNTS = [
  "how_far_ai_spreads",
  "years_to_peak",
  "ai_cost",
  "new_jobs_per_job_ended",
  "corporate_tax_rise_relative",
  "corporate_tax_rise_points",
  "ai_use_tax",
  "unemployment_benefit_amount",
  "unemployment_benefit_weeks",
] as const;
type Amount = (typeof AMOUNTS)[number];
const USES = Object.keys(NO_POLICY.revenue_use) as [keyof RevenueUse, ...(keyof RevenueUse)[]];

export const shape = z.object({
  amounts: z.array(z.object({ setting: z.enum(AMOUNTS), value: z.number() })),
  companies: z.enum(["not_mentioned", "lean", "reasoned_default", "grow", "freeze_hiring"]),
  evidence: z.enum(["not_mentioned", "tested_only", "tested_and_reasoned"]),
  money_goes_to: z.array(z.object({ use: z.enum(USES), share: z.number() })),
  own_speeds: z.array(z.object({ code: z.string(), how_far: z.number(), years: z.number() })),
  cannot_do: z.array(z.enum(topics)),
});
type Found = z.infer<typeof shape>;

const rules = scenarioRules(limits, keys);
const name = namer(keys);
const has = (kind: string, code: string) => keys[kind]!.some((one) => one.code === code);
const rounded = (value: number) => Number(value.toFixed(6));

export function check(found: Found): Checked<Parsed> {
  const amounts = new Map<Amount, number>(found.amounts.map((one) => [one.setting, one.value]));
  if (amounts.size < found.amounts.length) return { problem: "a setting is given twice" };
  if (amounts.has("corporate_tax_rise_relative") && amounts.has("corporate_tax_rise_points")) {
    return { problem: "the corporate tax rise is given in two ways" };
  }
  const ai: Parsed["patch"]["ai"] = {};
  const policy: Parsed["patch"]["policy"] = {};
  const patch: Parsed["patch"] = {};

  const spread = amounts.get("how_far_ai_spreads");
  const years = amounts.get("years_to_peak");
  const cost = amounts.get("ai_cost");
  if (spread !== undefined) ai.spread = spread;
  if (years !== undefined) ai.years_to_peak = years;
  if (cost !== undefined) ai.ai_cost_scale = cost;
  if (found.evidence !== "not_mentioned") ai.evidence = found.evidence;
  if (found.own_speeds.length) {
    const unknown = found.own_speeds.find(({ code }) => !has("occupation", code) && !has("industry", code));
    if (unknown) return { problem: "own_speeds has a code that isn't in the lists" };
    ai.overrides = found.own_speeds.map(({ code, how_far, years: own }) => ({
      occupation: has("occupation", code) ? code : null,
      industry: has("occupation", code) ? null : code,
      spread: how_far,
      years_to_peak: own,
    }));
  }
  if (Object.keys(ai).length) patch.ai = ai;
  if (found.companies !== "not_mentioned") patch.companies = { behaviour: found.companies, custom: null };
  const newJobs = amounts.get("new_jobs_per_job_ended");
  if (newJobs !== undefined) patch.new_work_per_job_automated = newJobs;

  const relative = amounts.get("corporate_tax_rise_relative");
  const points = amounts.get("corporate_tax_rise_points");
  if (relative !== undefined) policy.corporate_tax = { mode: "relative", change: relative };
  if (points !== undefined) policy.corporate_tax = { mode: "points", change: points };
  const highest = limits.highestCorporateTax;
  const rate = relative !== undefined ? settings.corporate_rate * (1 + relative) : settings.corporate_rate + (points ?? 0);
  if (rate > highest + 1e-12) return { problem: `the corporate tax rate would be above ${highest}` };
  const aiTax = amounts.get("ai_use_tax");
  if (aiTax !== undefined) policy.ai_usage_tax = aiTax;
  if (found.money_goes_to.length) {
    if (policy.corporate_tax || aiTax !== undefined) {
      const uses: RevenueUse = { ...NO_POLICY.revenue_use, deficit_reduction: 0 };
      for (const { use, share } of found.money_goes_to) uses[use] += share;
      const total = Object.values<number>({ ...uses }).reduce((sum, one) => sum + one, 0);
      if (Math.abs(total - 1) > 0.011) return { problem: "the shares in money_goes_to don't add up to 1" };
      // "A third each" can't be written exactly. What's left over goes to the largest.
      const largest = USES.reduce((best, use) => (uses[use] > uses[best] ? use : best));
      for (const use of USES) uses[use] = rounded(uses[use]);
      uses[largest] = rounded(1 - USES.reduce((sum, use) => sum + (use === largest ? 0 : uses[use]), 0));
      policy.revenue_use = uses;
    } else if (!found.cannot_do.includes("payments_without_tax")) {
      return { problem: "money_goes_to needs a tax; without one, use payments_without_tax in cannot_do" };
    }
  }
  const amount = amounts.get("unemployment_benefit_amount");
  const weeks = amounts.get("unemployment_benefit_weeks");
  if (amount !== undefined || weeks !== undefined) {
    policy.unemployment_benefits = { formula_scale: amount ?? 1, max_weeks_scale: weeks ?? 1 };
  }
  if (Object.keys(policy).length) patch.policy = policy;

  const whole = rules.safeParse(apply(settings.example, patch));
  if (!whole.success) {
    return { problem: whole.error.issues.map((one) => `${one.path.join(".")}: ${one.message}`).join("; ") };
  }
  const unsupported = [...new Set(found.cannot_do)].map((topic) => TOPICS[topic]);
  return { value: { patch, changes: changesIn(patch, name), unsupported } };
}

const list = (kind: string) => keys[kind]!.map(({ code, label }) => `${code} ${label}`).join("\n");
const facts = settings.tasks.parse.prompt
  .replace("{years}", limits.yearsToPeak.join(" to "))
  .replace("{ai_cost}", limits.aiCostScale.join(" to "))
  .replace("{benefits}", limits.benefitScale.join(" to "))
  .replace("{corporate_rate}", String(settings.corporate_rate))
  .replace("{highest_corporate_tax}", String(limits.highestCorporateTax))
  .replace("{occupations}", () => list("occupation"))
  .replace("{industries}", () => list("industry"));

export const question = (text: string): Question<Found, Parsed> => ({
  facts,
  asked: `The description, as a JSON string:\n${JSON.stringify(text)}`,
  shape,
  check,
});
