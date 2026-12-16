/** One question to a language model. It gets no tools, and its answer must pass a check. */

import Anthropic, { APIError } from "@anthropic-ai/sdk";
import { zodOutputFormat } from "@anthropic-ai/sdk/helpers/zod";
import type { z } from "zod";
import type { Rates, Task } from "./settings";

const ATTEMPTS = 2;
const MOST_WAIT_MS = 30_000;
const PER = 1_000_000;
// Prompts are mostly words and codes, whose tokens are longer than this many bytes.
const FEWEST_BYTES_A_TOKEN = 2;

export interface Tokens {
  input: number;
  cached_input: number;
  cache_write: number;
  output: number;
}

/** An answer that can be used, or what is wrong with it. */
export type Checked<T> = { value: T } | { problem: string };

export interface Question<Shape, T> {
  facts: string;
  asked: string;
  shape: z.ZodType<Shape>;
  check: (answer: Shape) => Checked<T>;
}

export interface Answer<T> {
  /** null if no answer passed. */
  value: T | null;
  tokens: Tokens;
  /** Dollars, counting a request that got no reply at its highest possible cost. */
  cost: number;
}

/** The service couldn't be reached or refused the request. */
export class Unavailable extends Error {
  constructor(readonly cost: number, readonly tokens: Tokens) {
    super("the language model can't be reached");
  }
}

export function costOf(tokens: Tokens, { long, ...usual }: Task["price"]): number {
  const prompt = tokens.input + tokens.cached_input + tokens.cache_write;
  const rates: Rates = long && prompt > long.above ? long : usual;
  return (Object.keys(tokens) as (keyof Tokens)[]).reduce((sum, kind) => sum + tokens[kind] * rates[kind], 0) / PER;
}

/** The most that one attempt can cost. */
function dearest({ facts, asked }: { facts: string; asked: string }, task: Task): number {
  // A second attempt also holds the first answer and what was wrong with it.
  const bytes = new TextEncoder().encode(facts + asked).length;
  const prompt = Math.ceil(bytes / FEWEST_BYTES_A_TOKEN) + 2 * task.most_tokens;
  return costOf({ input: 0, cached_input: 0, cache_write: prompt, output: task.most_tokens }, task.price);
}

export const mostCost = (question: { facts: string; asked: string }, task: Task) => ATTEMPTS * dearest(question, task);

export async function ask<Shape, T>(question: Question<Shape, T>, task: Task, apiKey: string): Promise<Answer<T>> {
  const client = new Anthropic({ apiKey, maxRetries: 0, timeout: MOST_WAIT_MS });
  const messages: Anthropic.MessageParam[] = [{ role: "user", content: question.asked }];
  const tokens: Tokens = { input: 0, cached_input: 0, cache_write: 0, output: 0 };
  let cost = 0;
  for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
    let reply: Anthropic.Message;
    try {
      reply = await client.messages.create({
        model: task.model,
        max_tokens: task.most_tokens,
        system: [{ type: "text", text: question.facts, cache_control: { type: "ephemeral" } }],
        messages,
        output_config: { effort: task.effort, format: zodOutputFormat(question.shape) },
      });
    } catch (error) {
      // A request that was turned down is free. Otherwise there's no telling what was charged.
      const free = error instanceof APIError && error.status !== undefined;
      throw new Unavailable(cost + (free ? 0 : dearest(question, task)), tokens);
    }
    const used: Tokens = {
      input: reply.usage.input_tokens,
      cached_input: reply.usage.cache_read_input_tokens ?? 0,
      cache_write: reply.usage.cache_creation_input_tokens ?? 0,
      output: reply.usage.output_tokens,
    };
    cost += costOf(used, task.price);
    for (const kind of Object.keys(tokens) as (keyof Tokens)[]) tokens[kind] += used[kind];
    if (reply.stop_reason === "refusal") break;
    const found = read(reply, question);
    if ("value" in found) return { value: found.value, tokens, cost };
    messages.push(
      { role: "assistant", content: reply.content },
      { role: "user", content: `That answer can't be used: ${found.problem}. Answer again, following every rule.` },
    );
  }
  return { value: null, tokens, cost };
}

function read<Shape, T>(reply: Anthropic.Message, { shape, check }: Question<Shape, T>): Checked<T> {
  if (reply.stop_reason === "max_tokens") return { problem: "it is too long" };
  let content: unknown;
  try {
    content = JSON.parse(reply.content.flatMap((one) => (one.type === "text" ? [one.text] : [])).join(""));
  } catch {
    return { problem: "it isn't JSON" };
  }
  const found = shape.safeParse(content);
  return found.success ? check(found.data) : { problem: found.error.issues.map((one) => `${one.path.join(".")}: ${one.message}`).join("; ") };
}
