/** What each control does to a scenario. Every function returns a new, valid scenario. */

import { NO_POLICY } from "./scenario";
import type { AiOverride, CompanyShares, Policy, RevenueUse, Scenario } from "./types";
import type { Parsed } from "./api";

export const FREED: (keyof CompanyShares)[] = ["layoffs", "freezes", "redeployment"];
export const SAVED: (keyof CompanyShares)[] = ["prices", "raises", "investment"];
const EVEN: CompanyShares = { layoffs: 0.5, freezes: 0.25, redeployment: 0.25, prices: 0.25, raises: 0.25, investment: 0.25 };
const DECIMALS = 1e6;

const tidy = (value: number): number => Math.round(value * DECIMALS) / DECIMALS;

/** Set one share and scale the others, so that they still add up to 1. */
export function split<K extends string>(shares: Record<K, number>, key: K, value: number, spare: K) {
  const set = tidy(Math.min(1, Math.max(0, value)));
  const others = (Object.keys(shares) as K[]).filter((one) => one !== key);
  const before = others.reduce((sum, one) => sum + shares[one], 0);
  const next: Record<K, number> = { ...shares, [key]: set };
  for (const one of others) {
    const share = before > 0 ? shares[one] / before : one === spare ? 1 : 0;
    next[one] = tidy((1 - set) * share);
  }
  // Rounding leaves a speck, which goes to the largest of the others.
  const largest = others.reduce((a, b) => (next[b] > next[a] ? b : a));
  next[largest] = tidy(1 - Object.entries<number>(next).reduce((sum, [one, share]) => (one === largest ? sum : sum + share), 0));
  return next;
}

export const setAi = (scenario: Scenario, ai: Partial<Scenario["ai"]>): Scenario => ({
  ...scenario,
  ai: { ...scenario.ai, ...ai },
});

export function setOverride(scenario: Scenario, change: AiOverride): Scenario {
  const same = (one: AiOverride) => one.occupation === change.occupation && one.industry === change.industry;
  const { overrides } = scenario.ai;
  const next = overrides.some(same) ? overrides.map((one) => (same(one) ? change : one)) : [...overrides, change];
  return setAi(scenario, { overrides: next });
}

export const dropOverride = (scenario: Scenario, gone: AiOverride): Scenario =>
  setAi(scenario, { overrides: scenario.ai.overrides.filter((one) => one !== gone) });

export function setBehaviour(scenario: Scenario, behaviour: Scenario["companies"]["behaviour"]): Scenario {
  const custom = behaviour === "custom" ? (scenario.companies.custom ?? EVEN) : null;
  return { ...scenario, companies: { behaviour, custom } };
}

export function setCompanyShare(scenario: Scenario, key: keyof CompanyShares, value: number): Scenario {
  const custom = scenario.companies.custom ?? EVEN;
  let next: CompanyShares;
  if (FREED.includes(key)) {
    const { layoffs, freezes, redeployment } = custom;
    next = { ...custom, ...split<string>({ layoffs, freezes, redeployment }, key, value, "redeployment") };
  } else {
    // What isn't used stays as profit, so these shares only have to fit inside 1.
    const others = SAVED.filter((one) => one !== key).reduce((sum, one) => sum + custom[one], 0);
    next = { ...custom, [key]: tidy(Math.min(value, 1 - others)) };
  }
  return { ...scenario, companies: { behaviour: "custom", custom: next } };
}

const raises = (policy: Policy) => policy.corporate_tax.change > 0 || policy.ai_usage_tax > 0;
const unused = (use: RevenueUse) => use.deficit_reduction === 1;

/** Change policies. New money goes to everyone equally until the visitor says otherwise. */
export function setPolicy(scenario: Scenario, change: Partial<Policy>): Scenario {
  const policy = { ...scenario.policy, ...change };
  if (!raises(policy)) policy.revenue_use = NO_POLICY.revenue_use;
  else if (!raises(scenario.policy) && unused(policy.revenue_use)) {
    policy.revenue_use = { ...NO_POLICY.revenue_use, deficit_reduction: 0, equal_payment_per_adult: 1 };
  }
  return { ...scenario, policy };
}

export function setUse(scenario: Scenario, key: keyof RevenueUse, value: number): Scenario {
  const spare = key === "deficit_reduction" ? "equal_payment_per_adult" : "deficit_reduction";
  const uses = split<keyof RevenueUse>({ ...scenario.policy.revenue_use }, key, value, spare);
  return { ...scenario, policy: { ...scenario.policy, revenue_use: uses } };
}

export const hasPolicies = ({ policy }: Scenario) =>
  raises(policy) || policy.unemployment_benefits.formula_scale !== 1 || policy.unemployment_benefits.max_weeks_scale !== 1;

/** The most a tax can rise before the rate passes the highest the model supports. */
export const highestRise = (mode: "relative" | "points", rate: number, highest: number) =>
  Math.floor((mode === "relative" ? highest / rate - 1 : highest - rate) * 100) / 100;

/** A scenario with the changes someone described in words. */
export function apply(scenario: Scenario, patch: Parsed["patch"]): Scenario {
  const { ai, companies, policy, ...rest } = patch;
  return {
    ...scenario,
    ...rest,
    ai: { ...scenario.ai, ...ai },
    companies: { ...scenario.companies, ...companies },
    policy: { ...scenario.policy, ...policy },
  };
}
