import { expect, it } from "vitest";
import type { Parsed } from "../../web/lib/api";
import { invented, sameSettings } from "../evals/compare";
import { HOW_MANY, whatIfs } from "../evals/whatifs";

const parsed = (patch: Parsed["patch"]): Parsed => ({ patch, changes: [], unsupported: [] });

it("there are enough what-ifs, all different, and each has a right answer", () => {
  const all = whatIfs();
  expect(new Set(all.map(({ text }) => text)).size).toBe(HOW_MANY);
  expect(all).toHaveLength(HOW_MANY);
  for (const { text, wanted } of all) {
    expect(text.length).toBeLessThanOrEqual(1000);
    expect(wanted.changes.length + wanted.unsupported.length, text).toBeGreaterThan(0);
  }
  expect(all.filter(({ wanted }) => wanted.unsupported.length).length).toBeGreaterThan(HOW_MANY / 5);
  expect(whatIfs()).toEqual(all);
});

it("a wrong amount, a missing setting and an extra one all count as wrong", () => {
  const wanted = parsed({ ai: { spread: 0.5, years_to_peak: 3 } });
  expect(sameSettings(parsed({ ai: { years_to_peak: 3, spread: 0.5 } }), wanted)).toBe(true);
  expect(sameSettings(parsed({ ai: { spread: 0.6, years_to_peak: 3 } }), wanted)).toBe(false);
  expect(sameSettings(parsed({ ai: { spread: 0.5 } }), wanted)).toBe(false);
  const more = parsed({ ai: { spread: 0.5, years_to_peak: 3 }, new_work_per_job_automated: 1 });
  expect(sameSettings(more, wanted)).toBe(false);
  expect(invented(more, wanted)).toEqual(["new_work_per_job_automated"]);
  expect(invented(wanted, wanted)).toEqual([]);
});
