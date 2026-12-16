import { describe, expect, it } from "vitest";
import { fromTemplate, outlineOf, outlineRequest, pieces, problemWith, requestOf, subgraph } from "@/lib/narration";
import { FIRST, nodes, result, site, values } from "./data";

const run = values(FIRST.name);
const last = run.quarters - 1;
const jobs = subgraph(run, "employment.total", last);
const request = requestOf(jobs);

describe("ready-made sentences", () => {
  it("pass the same check as a model's", () => {
    for (const { id, kind } of nodes.filter((node) => node.kind === "computed")) {
      const family = id.replace(/\.\{\w+\}$/, "");
      for (const one of run.members(family).slice(0, 2)) {
        const found = subgraph(run, one, last);
        expect(problemWith(fromTemplate(found), requestOf(found)), `${one} (${kind})`).toBeNull();
      }
    }
  });

  it("give every number a place to click", () => {
    const parts = pieces(fromTemplate(jobs), jobs).filter((one) => typeof one !== "string");
    expect(parts[0]).toMatchObject({ id: "employment.total", quarter: last });
    expect(parts.length).toBe(1 + jobs.inputs.length);
  });

  it("put the assumptions that matter most first", () => {
    const top = result(FIRST.name).drivers!.jobs!.top.map((one) => `parameter.${one.id}`);
    const known = top.find((one) => nodes.some((node) => node.id === one))!;
    expect(subgraph(run, "employment.total", last, top).assumptions[0]!.id).toBe(known);
  });
});

it("never tells a model any value", () => {
  expect(JSON.stringify(request)).not.toContain("value");
  expect(site.placeholder).toBe(true);
  // Only names and directions leave the browser, and they stand for the same request.
  expect(JSON.stringify(outlineOf(jobs))).not.toMatch(/value|label/);
  expect(outlineRequest(outlineOf(jobs), run)).toEqual(request);
});

describe("a model's text is refused", () => {
  const good = "Total jobs fell by {{n1}}.";
  it("unless it follows every rule", () => expect(problemWith(good, request)).toBeNull());
  it.each([
    ["it is empty", " "],
    ["it holds a digit", `${good} That is 5 of them.`],
    ["it holds a number word", `${good} That is half of them.`],
    ["it holds an unknown number", "Total jobs fell by {{n99}}."],
    ["a placeholder is broken", "Total jobs fell by {n1}."],
    ["the direction is wrong", "Total jobs rose by {{n1}}."],
    ["it claims a cause", `${good} This is because of AI.`],
    ["it leans on others", `${good} Studies show this.`],
    ["it is too long", `${good} ${"and so on ".repeat(60)}`],
    ["it adds a symbol", "Total jobs fell by {{n1}} %."],
  ])("when %s", (_, text) => expect(problemWith(text, request)).not.toBeNull());
});
