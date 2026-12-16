import { describe, expect, it } from "vitest";
import { flowsOf, spread, USES_OF_SAVINGS } from "@/lib/flows";
import { TraceError } from "@/lib/trace";
import { FIRST, graph, nodes, result, site, values } from "./data";

const run = values(FIRST.name);
const shown = result(FIRST.name);
const last = run.quarters - 1;

describe("the chain behind a number", () => {
  it("reaches a source from every number", () => {
    for (const { id, kind } of nodes.filter((node) => node.kind === "computed")) {
      const key = /\{(\w+)\}/.exec(id)?.[1];
      const one = key ? id.replace(`{${key}}`, site.keys[key]![0]!.code) : id;
      const kinds = new Set(graph.chain(one).map((step) => graph.find(step).node.kind));
      expect([...kinds].some((found) => found !== "computed"), `${id} (${kind})`).toBe(true);
    }
  });

  it("only leads to numbers that exist, and stops at the start", () => {
    for (const { id } of shown.tiles) {
      let steps = [{ id, quarter: last }];
      for (let depth = 0; depth < 4; depth++) {
        steps = steps.flatMap((one) => graph.inputs(one.id, one.quarter)).slice(0, 200);
        steps.forEach((one) => expect(graph.has(one.id), one.id).toBe(true));
      }
      graph.inputs(id, 0).forEach((one) => expect(one.quarter).toBe(0));
    }
  });

  it("looks one quarter back where the formula does", () => {
    const back = nodes.filter((node) => node.inputs.some((one) => one.endsWith("@previous")) && !node.id.includes("{"));
    expect(back.length).toBeGreaterThan(0);
    for (const { id, inputs } of back) {
      const name = inputs.find((one) => one.endsWith("@previous"))!.replace("@previous", "");
      if (!name.includes("{")) expect(graph.inputs(id, last)).toContainEqual({ id: name, quarter: last - 1 });
      expect(graph.inputs(id, last).some((one) => one.quarter === last - 1), id).toBe(true);
    }
  });

  it("refuses names it doesn't know", () => {
    expect(() => graph.find("no.such.number")).toThrow(TraceError);
    expect(() => run.label("employment.industry.nowhere")).toThrow(TraceError);
  });
});

describe("recorded values", () => {
  it("are the ones on the tiles", () => {
    for (const { id, view, quarter, central, baseline } of shown.tiles) {
      const found = run.value(id, view, quarter)!;
      expect(Math.abs(found - central)).toBeLessThanOrEqual(1e-6 * Math.max(Math.abs(central), Math.abs(baseline), 1));
    }
  });

  it("are there for every computed number, and for no source", () => {
    for (const { id, kind } of nodes) {
      const family = id.replace(/\.\{\w+\}$/, "");
      const first = kind === "computed" ? run.members(family)[0]! : id;
      expect(run.value(first, "scenario", last) === null, id).toBe(kind !== "computed");
    }
  });

  it("have names in plain words", () => {
    expect(run.label("employment.industry.Farm")).toContain("Farm");
    expect(run.label("displaced.paths.*")).not.toMatch(/[{}*]/);
    expect(run.name("income.real.fifth.3")).toBe("middle fifth");
  });
});

describe("the ripple map", () => {
  it.each(site.presets)("shows all the savings in $name, and nothing else", ({ name }) => {
    const one = values(name);
    const { flows } = flowsOf({ values: one } as Parameters<typeof flowsOf>[0]);
    for (let quarter = 0; quarter <= last; quarter++) {
      const drawn = flows.reduce((total, flow) => total + flow.byQuarter[quarter]!, 0);
      const listed = USES_OF_SAVINGS.reduce((total, use) => total + one.value(use.total, "diff", quarter)!, 0);
      const saved = one.value("savings.total", "diff", quarter)! + one.value("ai_spending.total", "diff", quarter)!;
      expect(Math.abs(drawn - listed)).toBeLessThanOrEqual(1e-4 * Math.max(listed, 1));
      expect(Math.abs(listed - saved)).toBeLessThanOrEqual(1e-3 * Math.max(saved, 1));
    }
  });

  it("adds the smallest industries together", () => {
    const codes = ["a", "b", "c", "d", "e", "f", "g", "h"];
    const made = {
      members: (family: string) => codes.map((code) => `${family}.${code}`),
      series: (id: string) => [10 - codes.indexOf(id.split(".").at(-1)!)],
    };
    const { industries, flows } = flowsOf({ values: made } as unknown as Parameters<typeof flowsOf>[0]);
    expect(industries).toEqual(["a", "b", "c", "d", "e", "f", "others"]);
    // The two smallest are 4 and 3.
    const others = flows.filter((flow) => flow.industry === "others");
    expect(others.map((flow) => flow.byQuarter)).toEqual(USES_OF_SAVINGS.map(() => [7]));
  });

  it("keeps labels apart and in order", () => {
    const placed = spread([10, 12, 14, 300], 40, 320);
    expect(placed).toEqual([20, 60, 100, 300]);
    expect(spread([310, 300], 40, 320)).toEqual([300, 260]);
  });
});
