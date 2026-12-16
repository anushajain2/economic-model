/** What a link's picture says. Only ready-made scenarios get numbers: anyone can write a link. */

import content from "../../data/preview.json";
import { tileRow } from "../../../web/lib/format";
import { fromToken, presetOf } from "../../../web/lib/scenario";
import type { Picture } from "../../../web/lib/picture";
import { describe } from "../../../web/lib/words";
import type { Preset, Scenario, Tile } from "../../../web/lib/types";
import { namer, scenarioRules, type Keys, type Limits } from "../../shared/scenario";

interface Content {
  build: string;
  placeholder: boolean;
  presets: (Pick<Preset, "name" | "label" | "scenario"> & { tiles: Tile[] })[];
  keys: Keys;
  limits: Limits;
}

export const preview = content as unknown as Content;
const rules = scenarioRules(preview.limits, preview.keys);
const name = namer(preview.keys);

/** null if the link isn't a scenario that the engine would run. */
export function pictureOf(token: string): Picture | null {
  const scenario: Scenario | null = fromToken(token);
  if (scenario === null || !rules.safeParse(scenario).success) return null;
  const settings = describe(scenario, name);
  const preset = presetOf(scenario, preview.presets);
  // A link's own title isn't shown, because strangers write links.
  if (!preset) return { title: "What would this change?", rows: [], settings, note: "Run it yourself" };
  const note = `${preview.placeholder ? "Made-up example economy. " : ""}Not a forecast.`;
  return { title: preset.label, rows: preset.tiles.map(tileRow), settings, note };
}
