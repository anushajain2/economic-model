/* Keeps files that never change under their address, so that a second visit starts quickly. */

const PREFIX = "ripple-";
const PYTHON = `${PREFIX}python`;
const SITE = `${PREFIX}site`;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

async function cacheFirst(name, request, isOld) {
  const cache = await caches.open(name);
  const kept = await cache.match(request);
  if (kept) return kept;
  const answer = await fetch(request);
  if (answer.ok) {
    await cache.put(request, answer.clone());
    if (isOld) {
      const others = await cache.keys();
      await Promise.all(others.filter((one) => isOld(new URL(one.url))).map((one) => cache.delete(one)));
    }
  }
  return answer;
}

async function networkFirst(request) {
  const cache = await caches.open(SITE);
  try {
    const answer = await fetch(request);
    if (answer.ok) await cache.put(request, answer.clone());
    return answer;
  } catch (error) {
    const kept = await cache.match(request);
    if (kept) return kept;
    throw error;
  }
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin) return;
  const build = url.searchParams.get("v");
  if (url.pathname.startsWith("/pyodide/")) {
    const folder = url.pathname.slice(0, url.pathname.lastIndexOf("/"));
    event.respondWith(cacheFirst(PYTHON, request, (one) => !one.pathname.startsWith(folder)));
  } else if (url.pathname.startsWith("/_next/static/") || url.pathname.startsWith("/workers/")) {
    event.respondWith(cacheFirst(SITE, request));
  } else if (url.pathname.startsWith("/data/") && build) {
    // Files of an older build are dropped as soon as a newer one arrives.
    event.respondWith(cacheFirst(`${PREFIX}data`, request, (one) => one.searchParams.get("v") !== build));
  } else if (request.mode === "navigate" || url.pathname === "/data/site.json") {
    event.respondWith(networkFirst(request));
  }
});
