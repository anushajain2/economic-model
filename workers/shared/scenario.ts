/**
 * The engine's rules for a scenario. Links and answers come from outside, so both services check
 * them here. `tests/fixtures/scenarios.json` keeps these rules and the engine's the same.
 */

import { z } from "zod";
import type { Coded, Scenario, Site } from "../../web/lib/types";

export type Limits = Site["limits"];
export type Keys = Record<string, Coded[]>;

const SUM_TOLERANCE = 1e-12;
const sum = (shares: number[]) => shares.reduce((total, one) => total + one, 0);
const isWhole = (shares: number[]) => Math.abs(sum(shares) - 1) <= SUM_TOLERANCE;
const share = z.number().min(0).max(1);
const name = z.string().min(1);

export function scenarioRules(limits: Limits, keys: Keys) {
  const years = z.number().min(limits.yearsToPeak[0]).max(limits.yearsToPeak[1]);
  const scale = z.number().min(limits.benefitScale[0]).max(limits.benefitScale[1]);
  const known = (kind: string) => {
    const codes = new Set(keys[kind]!.map((one) => one.code));
    return name.refine((code) => codes.has(code), `no ${kind} has this code`).nullable();
  };
  const override = z
    .strictObject({ occupation: known("occupation"), industry: known("industry"), spread: share, years_to_peak: years })
    .refine((one) => (one.occupation === null) !== (one.industry === null), "name either an occupation or an industry");
  const ai = z.strictObject({
    evidence: z.enum(["tested_only", "tested_and_reasoned"]),
    spread: share,
    years_to_peak: years,
    ai_cost_scale: z.number().min(limits.aiCostScale[0]).max(limits.aiCostScale[1]),
    overrides: z.array(override).refine(
      (all) => new Set(all.map((one) => `${one.occupation}|${one.industry}`)).size === all.length,
      "an occupation or industry is named twice",
    ),
  });
  const custom = z
    .strictObject({ layoffs: share, freezes: share, redeployment: share, prices: share, raises: share, investment: share })
    .refine((one) => isWhole([one.layoffs, one.freezes, one.redeployment]), "layoffs, freezes and redeployment must add up to 1")
    .refine((one) => sum([one.prices, one.raises, one.investment]) <= 1 + SUM_TOLERANCE, "companies can't use more than all the savings");
  const companies = z
    .strictObject({ behaviour: z.enum(["lean", "reasoned_default", "grow", "freeze_hiring", "custom"]), custom: custom.nullable() })
    .refine((one) => (one.behaviour === "custom") === (one.custom !== null), "custom behaviour and custom shares go together");
  const policy = z.strictObject({
    corporate_tax: z.strictObject({ mode: z.enum(["relative", "points"]), change: z.number().min(0) }),
    ai_usage_tax: share,
    revenue_use: z
      .strictObject({ equal_payment_per_adult: share, displaced_worker_payment: share, wage_subsidy: share, retraining: share, deficit_reduction: share })
      .refine((one) => isWhole(Object.values(one)), "the uses of the money must add up to 1"),
    unemployment_benefits: z.strictObject({ formula_scale: scale, max_weeks_scale: scale }),
  });
  return z.strictObject({
    scenario: name,
    label: name,
    version: z.strictObject({ data: name, trials: name, behaviour: name, engine: name }),
    start: z.string().regex(/^\d{4}Q[1-4]$/),
    horizon_quarters: z.number().int().min(1).max(limits.horizonQuarters),
    ai,
    companies,
    new_work_per_job_automated: share,
    policy,
    uncertainty: z.strictObject({ runs: z.number().int().min(1), seed: z.number().int().min(0) }),
  }) satisfies z.ZodType<Scenario>;
}

/** The label of a code, as the website shows it. */
export const namer = (keys: Keys) => (kind: string, code: string) => keys[kind]?.find((one) => one.code === code)?.label ?? code;
