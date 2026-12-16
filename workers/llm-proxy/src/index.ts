/**
 * The only code that calls a language model for visitors. It never stores or logs what people
 * type: kept answers are filed under a hash, and logs hold counts.
 */

import { z } from "zod";
import { ask, mostCost, type Question, Unavailable, type Tokens } from "./ask";
import * as match from "./match";
import * as narrate from "./narrate";
import * as parse from "./parse";
import { settings, type Env, type TaskName } from "./settings";

export { Counter } from "./counter";

const MOST_BYTES = 10_000;
const NO_TOKENS: Tokens = { input: 0, cached_input: 0, cache_write: 0, output: 0 };

interface Endpoint {
  task: TaskName;
  /** What is asked, or null if the body isn't a proper request. */
  read: (body: unknown) => Question<never, unknown> | null;
}

function endpoint<Body, Shape, T>(task: TaskName, body: z.ZodType<Body>, question: (body: Body) => Question<Shape, T>): Endpoint {
  return {
    task,
    read: (content) => {
      const found = body.safeParse(content);
      return found.success ? (question(found.data) as unknown as Question<never, unknown>) : null;
    },
  };
}

const tidy = (text: string) => text.normalize("NFC").trim().replace(/\s+/g, " ");
const typed = (most: number) => z.string().max(most).transform(tidy).refine((text) => text !== "");

const ENDPOINTS: Record<string, Endpoint> = {
  "parse-scenario": endpoint("parse", z.strictObject({ text: typed(1000) }), ({ text }) => parse.question(text)),
  "match-title": endpoint("match", z.strictObject({ title: typed(100) }), ({ title }) => match.question(title.toLowerCase())),
  narrate: endpoint("narrate", z.strictObject({ subgraph: narrate.outline }), ({ subgraph }) => narrate.question(subgraph)),
};

const FALLBACK = { status: 503, body: { fallback: true } };

interface Reply {
  status: number;
  body: unknown;
  tokens?: Tokens;
  cached?: boolean;
}

export default {
  async fetch(request, env, context): Promise<Response> {
    const start = Date.now();
    const allow = { "access-control-allow-origin": env.SITE, vary: "origin" };
    const name = /^\/api\/([a-z-]+)$/.exec(new URL(request.url).pathname)?.[1] ?? "";
    const found = Object.hasOwn(ENDPOINTS, name) ? ENDPOINTS[name]! : null;
    if (!found) return Response.json({ error: "not_found" }, { status: 404, headers: allow });
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: { ...allow, "access-control-allow-methods": "POST", "access-control-allow-headers": "content-type", "access-control-max-age": "86400" },
      });
    }
    let reply: Reply;
    try {
      reply = await answer(found, request, env, context);
    } catch {
      reply = FALLBACK;
    }
    const { input, cached_input, cache_write, output } = reply.tokens ?? NO_TOKENS;
    console.log(
      JSON.stringify({ endpoint: name, status: reply.status, cached: reply.cached ?? false, latency_ms: Date.now() - start, input_tokens: input + cached_input + cache_write, output_tokens: output }),
    );
    return Response.json(reply.body, { status: reply.status, headers: { ...allow, "cache-control": "no-store" } });
  },
} satisfies ExportedHandler<Env>;

async function answer({ task: name, read }: Endpoint, request: Request, env: Env, context: ExecutionContext): Promise<Reply> {
  if (request.method !== "POST") return { status: 405, body: { error: "method_not_allowed" } };
  if (request.headers.get("origin") !== env.SITE) return { status: 403, body: { error: "forbidden" } };
  if (!env.ANTHROPIC_API_KEY || !env.VISITOR_SALT) return FALLBACK;

  const visitor = await hash(`${env.VISITOR_SALT}|${network(request.headers.get("cf-connecting-ip") ?? "")}`);
  if (!(await env.COUNTER.getByName(`visits|${name}|${visitor}`).visit(settings.requests_an_hour))) {
    return { status: 429, body: { error: "too_many_requests" } };
  }
  const question = read(await body(request));
  if (!question) return { status: 400, body: { error: "bad_request" } };

  const task = settings.tasks[name];
  const spending = env.COUNTER.getByName(`spending|${new Date().toISOString().slice(0, 10)}`);
  const reserved = mostCost(question, task);
  if (!(await spending.reserve(reserved, settings.daily_dollars))) return FALLBACK;
  let spent = reserved;
  try {
    // The build changes with the prompts, the model and the data.
    const key = await hash([settings.build, name, question.asked].join("\n"));
    const kept = await env.CACHE.get(key, "json");
    if (kept !== null) {
      spent = 0;
      return { status: 200, body: kept, cached: true };
    }
    const { value, tokens, cost } = await ask(question, task, env.ANTHROPIC_API_KEY);
    spent = cost;
    if (value === null) return { status: 422, body: { error: "unparseable" }, tokens };
    context.waitUntil(env.CACHE.put(key, JSON.stringify(value), { expirationTtl: settings.cache_days * 86_400 }));
    return { status: 200, body: value, tokens };
  } catch (error) {
    if (!(error instanceof Unavailable)) throw error;
    spent = error.cost;
    return { ...FALLBACK, tokens: error.tokens };
  } finally {
    await spending.settle(reserved, spent);
  }
}

/** The request's JSON, or null if it isn't JSON or is too long. */
async function body(request: Request): Promise<unknown> {
  if (Number(request.headers.get("content-length") ?? 0) > MOST_BYTES) return null;
  const text = await request.text();
  if (text.length > MOST_BYTES) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

async function hash(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** An IPv4 address, or the half of an IPv6 address that stays the same for one home. */
export function network(address: string): string {
  if (!address.includes(":")) return address;
  const [before = "", after] = address.split("::");
  const head = before ? before.split(":") : [];
  const tail = after ? after.split(":") : [];
  const gap = after === undefined ? 0 : Math.max(0, 8 - head.length - tail.length);
  return [...head, ...Array<string>(gap).fill("0"), ...tail].slice(0, 4).map((part) => part.replace(/^0+(?=.)/, "")).join(":");
}
