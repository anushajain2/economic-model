/** Find the official occupations closest to a job title. Only codes on the list get through. */

import { z } from "zod";
import type { Question } from "./ask";
import { settings } from "./settings";

const MOST = 3;

export interface Candidate {
  soc: string;
  title: string;
  confidence: "high" | "medium" | "low";
}

const occupations = new Map(settings.keys["occupation"]!.map(({ code, label }) => [code, label]));
const facts = settings.tasks.match.prompt.replace("{occupations}", () =>
  [...occupations].map(([code, label]) => `${code} ${label}`).join("\n"),
);

const shape = z.object({
  candidates: z.array(z.object({ code: z.string(), confidence: z.enum(["high", "medium", "low"]) })),
});
type Found = z.infer<typeof shape>;

export const question = (title: string): Question<Found, { candidates: Candidate[] }> => ({
  facts,
  asked: `The job title, as a JSON string:\n${JSON.stringify(title)}`,
  shape,
  check: ({ candidates }) => {
    if (candidates.some(({ code }) => !occupations.has(code))) return { problem: "a code isn't on the list" };
    const unique = candidates.filter((one, place) => candidates.findIndex(({ code }) => code === one.code) === place);
    return {
      value: {
        candidates: unique.slice(0, MOST).map(({ code, confidence }) => ({ soc: code, title: occupations.get(code)!, confidence })),
      },
    };
  },
});
