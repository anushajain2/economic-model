/** Run a built service on this computer, with stand-ins for everything outside it. */

import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { convertV4MiniflareOptions, Log, LogLevel, Miniflare, Response, type Request } from "miniflare";

export const SITE = "https://ripple.test";
export const FOLDER = join(dirname(fileURLToPath(import.meta.url)), "..");
const build = (service: string, name = "") => join(FOLDER, "build", service, name);

export interface Asked {
  model: string;
  system: { text: string }[];
  messages: { role: string; content: unknown }[];
  output_config: { effort: string; format: { schema: object } };
  tools?: unknown;
  fallbacks?: unknown;
}

/** What the stand-in model says: an answer, or a way of failing. */
export type Said = object | "refuses" | "breaks" | "garbles" | "rambles";

const USAGE = { input_tokens: 100, output_tokens: 50, cache_read_input_tokens: 2000, cache_creation_input_tokens: 0 };

export class Proxy {
  readonly asked: Asked[] = [];
  readonly logs: string[] = [];
  private readonly says: Said[] = [];

  private constructor(readonly mf: Miniflare) {}

  static async start(secrets: Record<string, string> = { ANTHROPIC_API_KEY: "test-key", VISITOR_SALT: "salt" }): Promise<Proxy> {
    let proxy: Proxy | null = null;
    const mf = new Miniflare(convertV4MiniflareOptions({
      modules: [{ type: "ESModule", path: "index.js", contents: readFileSync(build("llm-proxy", "index.js"), "utf8") }],
      modulesRoot: "/",
      compatibilityDate: "2026-12-01",
      kvNamespaces: ["CACHE"],
      durableObjects: { COUNTER: { className: "Counter", useSQLite: true } },
      bindings: { SITE, ...secrets },
      log: new Log(LogLevel.ERROR),
      handleStructuredLogs: ({ message }) => { proxy!.logs.push(message); },
      outboundService: (request: Request) => proxy!.model(request),
    }));
    proxy = new Proxy(mf);
    await mf.ready;
    return proxy;
  }

  private async model(request: Request): Promise<Response> {
    if (request.url !== "https://api.anthropic.com/v1/messages") throw new Error(`unexpected request to ${request.url}`);
    this.asked.push((await request.json()) as Asked);
    const said = this.says.shift();
    if (said === undefined) throw new Error("the model wasn't expected to be asked");
    if (said === "breaks") return Response.json({ type: "error", error: { type: "api_error", message: "down" } }, { status: 500 });
    if (said === "garbles") return new Response("{", { headers: { "content-type": "application/json" } });
    const reply = (text: string, stop_reason: string) =>
      Response.json({ id: "msg_1", type: "message", role: "assistant", model: "stand-in", content: [{ type: "thinking", thinking: "", signature: "s" }, { type: "text", text }], stop_reason, stop_sequence: null, usage: USAGE });
    if (said === "refuses") return reply("", "refusal");
    if (said === "rambles") return reply('{"text": "', "max_tokens");
    return reply(JSON.stringify(said), "end_turn");
  }

  async ask(name: string, body: unknown, says: Said[] = [], visitor = "203.0.113.1", origin = SITE) {
    this.says.length = 0;
    this.says.push(...says);
    const answer = await this.mf.dispatchFetch(`https://api.ripple.test/api/${name}`, {
      method: "POST",
      headers: { "content-type": "application/json", origin, "cf-connecting-ip": visitor },
      body: typeof body === "string" ? body : JSON.stringify(body),
    });
    return { status: answer.status, body: (await answer.json()) as Record<string, unknown>, left: this.says.length };
  }

  async counter(name: string) {
    const all = await this.mf.getDurableObjectNamespace("COUNTER");
    return all.get(all.idFromName(name)) as unknown as { spent(): Promise<number>; reserve(dollars: number, most: number): Promise<boolean>; settle(reserved: number, spent: number): Promise<void> };
  }
}

export async function pictures(page: string): Promise<Miniflare> {
  const folder = build("og-image");
  const mf = new Miniflare(convertV4MiniflareOptions({
    modules: readdirSync(folder)
      .filter((name) => /\.(js|wasm|ttf)$/.test(name))
      .sort((a) => (a === "index.js" ? -1 : 1))
      .map((path) => ({
        type: path.endsWith(".js") ? "ESModule" as const : path.endsWith(".wasm") ? "CompiledWasm" as const : "Data" as const,
        path,
        contents: path.endsWith(".js") ? readFileSync(join(folder, path), "utf8") : readFileSync(join(folder, path)),
      })),
    modulesRoot: "/",
    compatibilityDate: "2026-12-01",
    bindings: { SITE },
    log: new Log(LogLevel.ERROR),
    outboundService: (request: Request) => {
      if (!request.url.startsWith(`${SITE}/s/`)) throw new Error(`unexpected request to ${request.url}`);
      return new Response(page, { headers: { "content-type": "text/html" } });
    },
  }));
  await mf.ready;
  return mf;
}
