/** Read the site's data while the pages are being built. */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Checks, Result, Site, TrialActivity } from "./types";

const read = (path: string) =>
  JSON.parse(readFileSync(join(process.cwd(), "public", "data", path), "utf8")) as unknown;

export const siteFile = () => read("site.json") as Site;
export const trialsFile = () => read("trials.json") as TrialActivity[];
export const checksFile = () => read("checks.json") as Checks;
export const presetFile = (name: string) => read(`presets/${name}/result.json`) as Result;
