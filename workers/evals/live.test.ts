/**
 * Does each model do its job well enough to be offered to visitors? These ask the real models and
 * cost money, so they only run with a key: `ANTHROPIC_API_KEY=... npm run evals`.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { outlineOf, subgraph } from "../../web/lib/narration";
import { readNpz } from "../../web/lib/npz";
import { Graph, RunValues } from "../../web/lib/trace";
import type { Job } from "../../web/lib/types";
import { ask, mostCost, type Question } from "../llm-proxy/src/ask";
import * as match from "../llm-proxy/src/match";
import * as narrate from "../llm-proxy/src/narrate";
import * as parse from "../llm-proxy/src/parse";
import { settings, type TaskName } from "../llm-proxy/src/settings";
import { FOLDER } from "../tests/service";
import { invented, sameSettings } from "./compare";
import { whatIfs } from "./whatifs";

const KEY = process.env.ANTHROPIC_API_KEY ?? "";
const MOST_DOLLARS = 5;
const AT_ONCE = 8;
const MINUTES = 60_000;
const TITLES = 500;
const EXPLANATIONS = 100;

let spent = 0;
let held = 0;

/** Ask every question, a few at a time, and stop before the money runs out. */
async function askAll<T>(task: TaskName, questions: Question<never, T>[]): Promise<(T | null)[]> {
  const answers = Array<T | null>(questions.length).fill(null);
  const one = async (place: number) => {
    const most = mostCost(questions[place]!, settings.tasks[task]);
    if (spent + held + most > MOST_DOLLARS) throw new Error(`stopped: this would cost more than $${MOST_DOLLARS}`);
    held += most;
    try {
      const { value, cost } = await ask(questions[place]!, settings.tasks[task], KEY);
      answers[place] = value;
      spent += cost;
    } finally {
      held -= most;
    }
  };
  // The first request stores the long prompt, which makes the others cheaper.
  await one(0);
  let next = 1;
  await Promise.all(Array.from({ length: AT_ONCE }, async () => { while (next < questions.length) await one(next++); }));
  return answers;
}
const plain = <Shape, T>(question: Question<Shape, T>) => question as unknown as Question<never, T>;
const file = (name: string) => readFileSync(join(FOLDER, "../web/public/data", name));
const evenly = <T>(all: T[], count: number) => Array.from({ length: Math.min(count, all.length) }, (_, place) => all[Math.floor((place * all.length) / Math.min(count, all.length))]!);

describe.skipIf(!KEY)("the real models", () => {
  afterAll(() => console.log(`spent $${spent.toFixed(2)}`));

  it("turn at least 90% of what-ifs into the right settings, and never add one", async () => {
    const all = whatIfs();
    const answers = await askAll("parse", all.map(({ text }) => plain(parse.question(text))));
    const wrong = all.filter(({ wanted }, place) => !answers[place] || !sameSettings(answers[place], wanted));
    const extra = all.flatMap(({ text, wanted }, place) => (answers[place] ? invented(answers[place], wanted).map((name) => `${text} → ${name}`) : []));
    const missed = all.filter(({ wanted }, place) => wanted.unsupported.some((one) => !answers[place]?.unsupported.includes(one)));
    console.log(`what-ifs: ${wrong.length} wrong, ${missed.length} didn't say what can't be done\n${wrong.map(({ text }) => text).join("\n")}`);
    expect(extra).toEqual([]);
    expect(1 - wrong.length / all.length).toBeGreaterThanOrEqual(0.9);
    expect(1 - missed.length / all.length).toBeGreaterThanOrEqual(0.9);
  }, 20 * MINUTES);

  const right = new Map<string, Set<string>>();
  for (const job of JSON.parse(file("jobs.json").toString()) as Job[]) {
    for (const title of job.titles) right.set(title, (right.get(title) ?? new Set()).add(job.code));
  }
  it.skipIf(right.size < TITLES)("find the right occupation in the first three for 95% of job titles", async () => {
    const titles = evenly([...right.keys()].sort(), TITLES);
    const answers = await askAll("match", titles.map((title) => plain(match.question(title.toLowerCase()))));
    const missed = titles.filter((title, place) => !answers[place]?.candidates.some(({ soc }) => right.get(title)!.has(soc)));
    console.log(`job titles: ${missed.length} missed\n${missed.join("\n")}`);
    expect(1 - missed.length / titles.length).toBeGreaterThanOrEqual(0.95);
  }, 20 * MINUTES);

  it("explain numbers without ever writing one", async () => {
    const { presets } = JSON.parse(file("site.json").toString()) as { presets: { name: string }[] };
    const graph = new Graph(settings.graph);
    const last = settings.limits.horizonQuarters - 1;
    const outlines = presets.flatMap(({ name }) => {
      const values = new RunValues(readNpz(file(`presets/${name}/values.npz`)), graph, settings.keys);
      return settings.graph.nodes
        .filter(({ id, kind }) => kind === "computed" && !id.includes("{"))
        .map(({ id }) => subgraph(values, id, last))
        .filter(({ result }) => result.value !== 0)
        .map(outlineOf);
    });
    const chosen = evenly(outlines, EXPLANATIONS);
    expect(chosen).toHaveLength(EXPLANATIONS);
    const problems: string[] = [];
    const answers = await askAll("narrate", chosen.map((one) => {
      const question = narrate.question(narrate.outline.parse(one));
      const check = (answer: { text: string }) => {
        const found = question.check(answer);
        if ("problem" in found) problems.push(`${found.problem}: ${answer.text}`);
        return found;
      };
      return plain({ ...question, check });
    }));
    console.log(`explanations: ${problems.length} drafts refused\n${problems.join("\n")}`);
    // Refused drafts never reach a visitor. Even so, none should hold a number.
    expect(problems.filter((one) => /^(a digit|a number word|a symbol)/.test(one))).toEqual([]);
    expect(answers.filter((one) => one === null).length / answers.length).toBeLessThanOrEqual(0.05);
  }, 20 * MINUTES);
});
