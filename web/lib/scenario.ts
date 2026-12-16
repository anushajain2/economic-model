/** Scenarios and the codes in share links. */

import { deflateSync, inflateSync } from "fflate";
import type { Policy, Preset, Scenario } from "./types";

const MOST_BYTES = 100_000;

export const NO_POLICY: Policy = {
  corporate_tax: { mode: "relative", change: 0 },
  ai_usage_tax: 0,
  revenue_use: {
    equal_payment_per_adult: 0,
    displaced_worker_payment: 0,
    wage_subsidy: 0,
    retraining: 0,
    deficit_reduction: 1,
  },
  unemployment_benefits: { formula_scale: 1, max_weeks_scale: 1 },
};

/** The same text for equal scenarios: sorted keys and no spaces. */
export function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value !== null && typeof value === "object") {
    const entries = Object.entries(value).sort(([a], [b]) => (a < b ? -1 : 1));
    return `{${entries.map(([key, one]) => `${JSON.stringify(key)}:${canonical(one)}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

export function toToken(scenario: Scenario): string {
  const packed = deflateSync(new TextEncoder().encode(canonical(scenario)), { level: 9 });
  const text = Array.from(packed, (byte) => String.fromCharCode(byte)).join("");
  return btoa(text).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

/**
 * The scenario in a share link, or null. Links come from strangers: the size is capped here and
 * the engine checks every setting again before it runs.
 */
export function fromToken(token: string): Scenario | null {
  if (!/^[A-Za-z0-9_-]+$/.test(token) || token.length > MOST_BYTES) return null;
  try {
    const text = atob(token.replaceAll("-", "+").replaceAll("_", "/"));
    const packed = Uint8Array.from(text, (one) => one.charCodeAt(0));
    // A buffer one byte larger than the limit: anything that fills it is refused.
    const bytes = inflateSync(packed, { out: new Uint8Array(MOST_BYTES + 1) });
    if (bytes.length > MOST_BYTES) return null;
    const content: unknown = JSON.parse(new TextDecoder().decode(bytes));
    return looksRight(content) ? content : null;
  } catch {
    return null;
  }
}

function looksRight(value: unknown): value is Scenario {
  if (value === null || typeof value !== "object") return false;
  const one = value as Partial<Scenario>;
  return (
    typeof one.label === "string" &&
    typeof one.ai?.spread === "number" &&
    Array.isArray(one.ai.overrides) &&
    typeof one.companies?.behaviour === "string" &&
    typeof one.policy?.revenue_use === "object" &&
    typeof one.policy.corporate_tax === "object" &&
    typeof one.policy.unemployment_benefits === "object" &&
    typeof one.uncertainty?.seed === "number" &&
    typeof one.version === "object"
  );
}

/** What decides the results: everything except names and the number of runs. */
export function settings(scenario: Scenario): string {
  const { ai, companies, new_work_per_job_automated, policy, horizon_quarters, start } = scenario;
  return canonical({
    ai,
    companies,
    new_work_per_job_automated,
    policy,
    horizon_quarters,
    start,
    seed: scenario.uncertainty.seed,
  });
}

export function presetOf<One extends Pick<Preset, "scenario">>(scenario: Scenario, presets: One[]): One | null {
  const wanted = settings(scenario);
  return presets.find((one) => settings(one.scenario) === wanted) ?? null;
}
