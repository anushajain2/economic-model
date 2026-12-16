/**
 * Explain a number in plain English. The request only names numbers: their labels and formulas
 * are looked up here, and the model is never told a value.
 */

import { z } from "zod";
import { MOST_WORDS, outlineRequest, problemWith, TOP_ASSUMPTIONS, TOP_CAUSES } from "../../../web/lib/narration";
import { Graph, RunValues } from "../../../web/lib/trace";
import type { Question } from "./ask";
import { settings } from "./settings";

const names = new RunValues(new Map(), new Graph(settings.graph), settings.keys);

const known = z.string().max(200).refine((id) => {
  try {
    return names.label(id) !== "";
  } catch {
    return false;
  }
}, "no number has this id");
const moved = z.strictObject({ id: known, direction: z.enum(["rose", "fell"]) });

export const outline = z.strictObject({
  result: moved,
  inputs: z.array(moved).max(TOP_CAUSES),
  assumptions: z.array(known).max(TOP_ASSUMPTIONS),
});

const shape = z.object({ text: z.string() });
const facts = settings.tasks.narrate.prompt.replace("{most_words}", String(MOST_WORDS));

export function question(found: z.infer<typeof outline>): Question<z.infer<typeof shape>, { text: string }> {
  const request = outlineRequest(found, names);
  return {
    facts,
    asked: JSON.stringify(request, null, 1),
    shape,
    check: ({ text }) => {
      const problem = problemWith(text, request);
      return problem === null ? { value: { text: text.trim() } } : { problem };
    },
  };
}
