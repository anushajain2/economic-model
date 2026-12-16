/**
 * Gather what the two services need into one file each: prompts, models, posted prices, labels
 * and the ready-made results. Run `make web-data` first.
 */

import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parse } from "yaml";

const root = new URL("../../", import.meta.url);
const read = (name) => readFileSync(new URL(name, root), "utf8");
const site = JSON.parse(read("web/public/data/site.json"));
const { live } = parse(read("config/llm.yaml"));
const { prices } = parse(read("prices/ai_price_lists.yaml"));

function priceOf(model) {
  const known = prices.filter((one) => one.version === model).sort((a, b) => String(a.read_on).localeCompare(String(b.read_on)));
  if (!known.length) throw new Error(`no posted price for ${model}: add it to prices/ai_price_lists.yaml`);
  const { input, cached_input, cache_write, output, long } = known.at(-1);
  return { input, cached_input, cache_write, output, ...(long ? { long } : {}) };
}

const tasks = Object.fromEntries(
  Object.entries(live.tasks).map(([name, task]) => [name, { ...task, price: priceOf(task.model), prompt: read(`prompts/${task.prompt}`) }]),
);
const labels = { keys: site.keys, limits: site.limits };
const proxy = {
  tasks,
  daily_dollars: live.daily_dollars,
  requests_an_hour: live.requests_an_hour,
  cache_days: live.cache_days,
  graph: JSON.parse(read("web/public/data/graph.json")),
  example: site.presets[0].scenario,
  corporate_rate: site.registry.find((one) => one.id === "tax.corporate_rate").value,
  ...labels,
};
const preview = {
  placeholder: site.placeholder,
  presets: site.presets.map(({ name, label, scenario }) => ({
    name,
    label,
    scenario,
    tiles: JSON.parse(read(`web/public/data/presets/${name}/result.json`)).tiles,
  })),
  ...labels,
};

const out = new URL("../data/", import.meta.url);
mkdirSync(out, { recursive: true });
for (const [name, content] of Object.entries({ proxy, preview })) {
  // Answers kept from before a change to any of this aren't used again.
  const build = createHash("sha256").update(JSON.stringify(content)).digest("hex").slice(0, 16);
  writeFileSync(new URL(`${name}.json`, out), JSON.stringify({ build, ...content }));
}
process.stdout.write(`wrote    ${fileURLToPath(out)}\n`);
