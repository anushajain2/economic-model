/** Pictures for links to the website, and the tags in a page that point to them. */

import { initWasm, Resvg } from "@resvg/resvg-wasm";
import engine from "@resvg/resvg-wasm/index_bg.wasm";
import regular from "@expo-google-fonts/inter/400Regular/Inter_400Regular.ttf";
import bold from "@expo-google-fonts/inter/600SemiBold/Inter_600SemiBold.ttf";
import { pictureOf, preview } from "./describe";
import { HEIGHT, WIDTH, type Measure } from "../../../web/lib/picture";
import { draw, escape, text } from "./picture";

const DAY = 86_400;
const font = { fontBuffers: [new Uint8Array(regular), new Uint8Array(bold)], loadSystemFonts: false, defaultFontFamily: "Inter" };
let ready: Promise<void> | null = null;

const measure: Measure = (content, size, bold) => {
  const drawn = new Resvg(`<svg xmlns="http://www.w3.org/2000/svg" width="9999" height="200">${text(content, 0, 100, size, bold)}</svg>`, { font });
  const width = drawn.getBBox()?.width ?? 0;
  drawn.free();
  return width;
};

export default {
  async fetch(request, env, context): Promise<Response> {
    const url = new URL(request.url);
    if (request.method !== "GET" && request.method !== "HEAD") return new Response(null, { status: 405 });
    const token = /^\/og\/([\w-]+)\.png$/.exec(url.pathname)?.[1];
    if (token) return image(token, url, context);
    const shared = /^\/s\/([\w-]+)$/.exec(url.pathname)?.[1];
    return shared ? page(shared, request, env) : new Response("Not found", { status: 404 });
  },
} satisfies ExportedHandler<{ SITE: string }>;

async function image(token: string, url: URL, context: ExecutionContext): Promise<Response> {
  const cache = (caches as unknown as { default: Cache }).default;
  const key = `${url.origin}/og/${preview.build}/${token}.png`;
  const kept = await cache.match(key);
  if (kept) return kept;
  const picture = pictureOf(token);
  if (!picture) return new Response("This link doesn't hold a scenario", { status: 404 });
  await (ready ??= initWasm(engine));
  const drawing = new Resvg(draw(picture, measure), { font });
  const made = drawing.render();
  const answer = new Response(made.asPng(), {
    headers: { "content-type": "image/png", "cache-control": `public, max-age=${DAY}` },
  });
  made.free();
  drawing.free();
  context.waitUntil(cache.put(key, answer.clone()));
  return answer;
}

/** The website's page for a scenario, with tags that tell other sites which picture to show. */
async function page(token: string, request: Request, env: { SITE: string }): Promise<Response> {
  const answer = await fetch(new Request(`${env.SITE}/s/${token}`, { method: request.method, headers: request.headers }));
  const picture = pictureOf(token);
  if (!picture) return answer;
  const tags = {
    "og:title": picture.title,
    "og:description": picture.settings.join(". "),
    "og:image": `${new URL(request.url).origin}/og/${token}.png`,
    "og:image:width": String(WIDTH),
    "og:image:height": String(HEIGHT),
    "twitter:card": "summary_large_image",
  };
  const head = Object.entries(tags).map(([name, value]) => `<meta property="${name}" content="${escape(value)}">`).join("");
  return new HTMLRewriter().on("head", { element: (element) => void element.append(head, { html: true }) }).transform(answer);
}
