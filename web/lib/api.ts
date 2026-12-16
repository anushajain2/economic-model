/** The three live features that use a language model. Each has a fallback that needs nothing. */

import { fromTemplate, problemWith, requestOf, type Subgraph } from "./narration";
import type { Scenario } from "./types";

const ADDRESS = process.env.NEXT_PUBLIC_API_URL;

export const liveFeatures = Boolean(ADDRESS);

export interface Parsed {
  patch: Partial<Pick<Scenario, "new_work_per_job_automated">> & {
    ai?: Partial<Scenario["ai"]>;
    companies?: Partial<Scenario["companies"]>;
    policy?: Partial<Scenario["policy"]>;
  };
  changes: string[];
  unsupported: string[];
}

async function ask<T>(name: string, body: unknown): Promise<T | null> {
  if (!ADDRESS) return null;
  try {
    const answer = await fetch(`${ADDRESS}/api/${name}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    return answer.ok ? ((await answer.json()) as T) : null;
  } catch {
    return null;
  }
}

export const parseScenario = (text: string) => ask<Parsed>("parse-scenario", { text });

export const matchTitle = async (title: string) =>
  (await ask<{ candidates: { soc: string }[] }>("match-title", { title }))?.candidates.map(({ soc }) => soc) ?? [];

/** A model's text, or a ready-made sentence if there is none or it breaks a rule. */
export async function narrate(found: Subgraph): Promise<string> {
  const ready = fromTemplate(found);
  if (found.kind !== "computed" || found.result.value === 0) return ready;
  const request = requestOf(found);
  const text = (await ask<{ text: string }>("narrate", { subgraph: request }))?.text;
  return text !== undefined && problemWith(text, request) === null ? text : ready;
}
