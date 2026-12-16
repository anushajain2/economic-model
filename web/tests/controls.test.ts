import { describe, expect, it } from "vitest";
import * as controls from "@/lib/controls";
import { NO_POLICY, presetOf } from "@/lib/scenario";
import type { RevenueUse, Scenario } from "@/lib/types";
import { FIRST, site } from "./data";

const start = FIRST.scenario;
const sum = (shares: object) => Object.values(shares).reduce((a: number, b: number) => a + b, 0);
const raised = (one: Scenario) =>
  controls.setPolicy(one, { corporate_tax: { mode: "relative", change: 0.2 } });

describe("shares", () => {
  it("always add up to one, whatever is moved", () => {
    let uses: RevenueUse = { ...NO_POLICY.revenue_use };
    const keys = Object.keys(uses) as (keyof RevenueUse)[];
    for (let turn = 0; turn < 300; turn++) {
      const key = keys[(turn * 7) % keys.length]!;
      uses = controls.split<keyof RevenueUse>({ ...uses }, key, ((turn * 37) % 101) / 100, "deficit_reduction");
      expect(Math.abs(sum(uses) - 1)).toBeLessThan(1e-12);
      expect(Math.min(...Object.values(uses as unknown as Record<string, number>))).toBeGreaterThanOrEqual(0);
    }
  });

  it("keep the others in proportion", () => {
    expect(controls.split<string>({ a: 0.2, b: 0.6, c: 0.2 }, "a", 0.6, "c")).toEqual({ a: 0.6, b: 0.3, c: 0.1 });
  });

  it("give the rest to the spare one when the others are empty", () => {
    expect(controls.split<string>({ a: 1, b: 0, c: 0 }, "a", 0.4, "c")).toEqual({ a: 0.4, b: 0, c: 0.6 });
  });
});

describe("policies", () => {
  it("make the AI dividend from the first preset by raising one tax", () => {
    expect(presetOf(raised(start), site.presets)?.name).toBe("ai_dividend");
  });

  it("return to the first preset when they are switched off", () => {
    const moved = controls.setUse(raised(start), "retraining", 0.5);
    const off = controls.setPolicy(moved, { corporate_tax: { mode: "relative", change: 0 } });
    expect(presetOf(off, site.presets)?.name).toBe(FIRST.name);
  });

  it("keep the visitor's split when a second tax is added", () => {
    const moved = controls.setUse(raised(start), "retraining", 0.5);
    const both = controls.setPolicy(moved, { ai_usage_tax: 0.1 });
    expect(both.policy.revenue_use).toEqual(moved.policy.revenue_use);
  });

  it("know when there are any", () => {
    expect(controls.hasPolicies(start)).toBe(false);
    expect(controls.hasPolicies(raised(start))).toBe(true);
    const longer = { unemployment_benefits: { formula_scale: 1, max_weeks_scale: 1.5 } };
    expect(controls.hasPolicies(controls.setPolicy(start, longer))).toBe(true);
  });

  it("can't raise the tax rate past the limit", () => {
    const { highestCorporateTax } = site.limits;
    expect(0.21 * (1 + controls.highestRise("relative", 0.21, highestCorporateTax))).toBeLessThanOrEqual(highestCorporateTax);
    expect(0.21 + controls.highestRise("points", 0.21, highestCorporateTax)).toBeLessThanOrEqual(highestCorporateTax + 1e-12);
  });
});

describe("companies", () => {
  it("only have their own shares when they are custom", () => {
    expect(controls.setBehaviour(start, "lean").companies).toEqual({ behaviour: "lean", custom: null });
    expect(controls.setBehaviour(start, "custom").companies.custom).not.toBeNull();
  });

  it("can't use more than all the savings", () => {
    let one = controls.setBehaviour(start, "custom");
    for (const key of controls.SAVED) one = controls.setCompanyShare(one, key, 1);
    const { prices, raises, investment, layoffs, freezes, redeployment } = one.companies.custom!;
    expect(prices + raises + investment).toBeLessThanOrEqual(1);
    expect(layoffs + freezes + redeployment).toBeCloseTo(1, 12);
    const fired = controls.setCompanyShare(one, "layoffs", 1).companies.custom!;
    expect([fired.layoffs, fired.freezes, fired.redeployment]).toEqual([1, 0, 0]);
  });
});

it("gives an occupation its own speed, changes it and takes it away", () => {
  const own = { occupation: "Clerks", industry: null, spread: 1, years_to_peak: 2 };
  const added = controls.setOverride(start, own);
  const changed = controls.setOverride(added, { ...own, spread: 0.5 });
  expect(changed.ai.overrides).toEqual([{ ...own, spread: 0.5 }]);
  expect(controls.dropOverride(changed, changed.ai.overrides[0]!).ai.overrides).toEqual([]);
  expect(start.ai.overrides).toEqual([]);
});

it("applies only what a description changes", () => {
  const next = controls.apply(start, { ai: { years_to_peak: 2 }, new_work_per_job_automated: 0.3 });
  expect(next).toEqual({ ...start, ai: { ...start.ai, years_to_peak: 2 }, new_work_per_job_automated: 0.3 });
});
