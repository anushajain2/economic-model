/** What `npm run data` gathered, and what the service is given when it runs. */

import content from "../../data/proxy.json";
import type { GraphFile, Scenario } from "../../../web/lib/types";
import type { Keys, Limits } from "../../shared/scenario";
import type { Counter } from "./counter";

export type TaskName = "parse" | "match" | "narrate";

export interface Rates {
  input: number; // dollars per million tokens, as posted
  cached_input: number;
  cache_write: number;
  output: number;
}

export interface Task {
  model: string;
  effort: "low" | "medium" | "high";
  most_tokens: number;
  prompt: string;
  price: Rates & { long?: Rates & { above: number } };
}

interface Content {
  build: string;
  tasks: Record<TaskName, Task>;
  daily_dollars: number;
  requests_an_hour: number;
  cache_days: number;
  corporate_rate: number;
  graph: GraphFile;
  example: Scenario;
  keys: Keys;
  limits: Limits;
}

export const settings = content as unknown as Content;

export interface Env {
  CACHE: KVNamespace;
  COUNTER: DurableObjectNamespace<Counter>;
  /** The website's address, the only one whose pages may ask. */
  SITE: string;
  // Secrets. Without them every request is told to use the fallback.
  ANTHROPIC_API_KEY?: string;
  VISITOR_SALT?: string;
}
