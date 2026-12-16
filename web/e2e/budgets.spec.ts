/** Speed and size, on a slowed-down processor and a phone's network. */

import { expect, test } from "@playwright/test";
import { brotliCompressSync } from "node:zlib";

const SLOWER = 4;
const NETWORK = { offline: false, latency: 40, downloadThroughput: (10 * 1024 * 1024) / 8, uploadThroughput: (5 * 1024 * 1024) / 8 };
const FIRST_PAINT_MS = 1500;
const INTERACTIVE_MS = 2500;
const MOST_SCRIPT_BYTES = 300 * 1024;

test("the front page is quick and small", async ({ page, isMobile }) => {
  test.skip(!isMobile, "budgets are for phones");
  const phone = await page.context().newCDPSession(page);
  await phone.send("Network.enable");
  await phone.send("Network.emulateNetworkConditions", NETWORK);
  await phone.send("Emulation.setCPUThrottlingRate", { rate: SLOWER });
  const scripts = new Map<string, number>();
  page.on("response", async (answer) => {
    if (!answer.url().endsWith(".js") || answer.url().includes("/sw.js")) return;
    const content = await answer.body().catch(() => null);
    if (content) scripts.set(answer.url(), brotliCompressSync(content).length);
  });
  await page.goto("/", { waitUntil: "commit" });
  await expect(page.locator("[data-chart=ripple-map] path").first()).toBeAttached();
  const ready = await page.evaluate(() => performance.now());
  const paint = await page.evaluate(() => performance.getEntriesByName("first-contentful-paint")[0]!.startTime);
  await page.waitForLoadState("networkidle");
  const size = [...scripts.values()].reduce((a, b) => a + b, 0);
  process.stdout.write(`paint ${Math.round(paint)} ms, map ${Math.round(ready)} ms, scripts ${Math.round(size / 1024)} KB\n`);
  expect(paint).toBeLessThan(FIRST_PAINT_MS);
  expect(ready).toBeLessThan(INTERACTIVE_MS);
  expect(size).toBeLessThan(MOST_SCRIPT_BYTES);
});
