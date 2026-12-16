import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, it } from "vitest";
import preview from "../data/preview.json";
import { FOLDER } from "./service";
import { scenarioRules, type Keys, type Limits } from "../shared/scenario";

const { cases } = JSON.parse(readFileSync(join(FOLDER, "../tests/fixtures/scenarios.json"), "utf8")) as {
  cases: { name: string; change: Record<string, unknown>; ok: boolean }[];
};
const rules = scenarioRules(preview.limits as unknown as Limits, preview.keys as unknown as Keys);

it.each(cases)("$name", ({ change, ok }) => {
  const content = structuredClone(preview.presets[0]!.scenario) as Record<string, unknown>;
  for (const [path, value] of Object.entries(change)) {
    const names = path.split(".");
    const last = names.pop()!;
    (names.reduce((part, name) => part[name] as Record<string, unknown>, content))[last] = value;
  }
  expect(rules.safeParse(content).success).toBe(ok);
});
