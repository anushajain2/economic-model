import { deflateSync } from "fflate";
import { describe, expect, it } from "vitest";
import { canonical, fromToken, presetOf, settings, toToken } from "@/lib/scenario";
import { FIRST, site } from "./data";

const pack = (text: string) =>
  Buffer.from(deflateSync(new TextEncoder().encode(text))).toString("base64url");

describe("share links", () => {
  it.each(site.presets)("reads the engine's own link for $name", ({ token, scenario }) => {
    expect(fromToken(token)).toEqual(scenario);
  });

  it("come back exactly as they were", () => {
    const changed = { ...FIRST.scenario, ai: { ...FIRST.scenario.ai, spread: 0.35 } };
    expect(fromToken(toToken(changed))).toEqual(changed);
  });

  it.each([
    ["nothing", ""],
    ["other characters", "abc$"],
    ["no compressed text", "abcd"],
    ["no scenario", pack('{"a":1}')],
    ["a list", pack("[]")],
    ["broken JSON", pack("{")],
    ["far too much text", pack(" ".repeat(5_000_000))],
    ["too long a code", "A".repeat(200_000)],
    ["a good scenario with too much after it", pack(JSON.stringify(FIRST.scenario) + " ".repeat(5_000_000))],
  ])("refuse %s", (_, token) => {
    expect(fromToken(token)).toBeNull();
  });
});

it("writes equal scenarios the same way", () => {
  expect(canonical({ b: [1, { d: null, c: "x" }], a: 0.5 })).toBe('{"a":0.5,"b":[1,{"c":"x","d":null}]}');
});

describe("a preset", () => {
  it("is recognised whatever its name and number of runs", () => {
    const renamed = { ...FIRST.scenario, label: "x", uncertainty: { ...FIRST.scenario.uncertainty, runs: 64 } };
    expect(presetOf(renamed, site.presets)?.name).toBe(FIRST.name);
  });

  it("is no longer one after a change", () => {
    const changed = { ...FIRST.scenario, new_work_per_job_automated: 0.5 };
    expect(presetOf(changed, site.presets)).toBeNull();
    expect(settings(changed)).not.toBe(settings(FIRST.scenario));
  });
});
