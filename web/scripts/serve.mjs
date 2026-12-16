/** Serve the built site as a static host would: clean addresses, rewrites and compression. */

import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { createBrotliCompress, constants } from "node:zlib";

const OUT = fileURLToPath(new URL("../out", import.meta.url));
const PORT = Number(process.env.PORT ?? 4173);
const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".txt": "text/plain",
};
const PACKED = new Set([".html", ".js", ".mjs", ".css", ".json", ".wasm", ".txt"]);

function find(path) {
  const rewritten = /^\/(s|embed)\/[^/]+$/.exec(path);
  const name = rewritten ? `/${rewritten[1]}` : path;
  const inside = normalize(join(OUT, name));
  if (!inside.startsWith(OUT)) return null;
  return [inside, `${inside}.html`, join(inside, "index.html")].find((one) => existsSync(one) && statSync(one).isFile()) ?? null;
}

createServer((request, answer) => {
  const { pathname } = new URL(request.url, "http://localhost");
  const file = find(decodeURIComponent(pathname));
  const shown = file ?? join(OUT, "404.html");
  const kind = extname(shown);
  const pack = PACKED.has(kind) && /\bbr\b/.test(request.headers["accept-encoding"] ?? "");
  answer.writeHead(file ? 200 : 404, {
    "content-type": TYPES[kind] ?? "application/octet-stream",
    "cache-control": pathname.startsWith("/_next/static/") ? "public, max-age=31536000, immutable" : "no-cache",
    ...(pack ? { "content-encoding": "br" } : {}),
  });
  const content = createReadStream(shown);
  (pack ? content.pipe(createBrotliCompress({ params: { [constants.BROTLI_PARAM_QUALITY]: 5 } })) : content).pipe(answer);
}).listen(PORT, "127.0.0.1");
