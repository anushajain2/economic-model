/** The files that `make web-data` writes, as the pages load them. */

import { readFileSync } from "node:fs";
import { readNpz } from "@/lib/npz";
import { Graph, RunValues } from "@/lib/trace";
import type { GraphFile, Result, Site } from "@/lib/types";

const path = (name: string) => new URL(`../public/data/${name}`, import.meta.url);
const json = <T>(name: string) => JSON.parse(readFileSync(path(name), "utf8")) as T;

export const site = json<Site>("site.json");
export const graph = new Graph(json<GraphFile>("graph.json"));
export const nodes = json<GraphFile>("graph.json").nodes;
export const result = (name: string) => json<Result>(`presets/${name}/result.json`);
export const values = (name: string) =>
  new RunValues(readNpz(readFileSync(path(`presets/${name}/values.npz`))), graph, site.keys);
export const FIRST = site.presets[0]!;
