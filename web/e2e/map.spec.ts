/** The ripple map draws each preset's dollars to scale, with labels that can be read. */

import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import type { Site } from "@/lib/types";

const site = JSON.parse(readFileSync("public/data/site.json", "utf8")) as Site;

for (const { name, label, token } of site.presets) {
  for (const width of [375, 1280]) {
    test(`${name} at ${width} wide`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(`/s/${token}`);
      await expect(page.getByRole("heading", { level: 1 })).toHaveText(label);
      const map = page.locator("[data-chart=ripple-map]");
      await expect(map.locator("path").first()).toBeAttached();

      const boxes = await map.locator(":scope > div").evaluateAll((all) =>
        all.map((one) => {
          const { left, right, top, bottom } = one.getBoundingClientRect();
          return { text: one.textContent, left, right, top, bottom };
        }),
      );
      for (const [place, one] of boxes.entries()) {
        for (const other of boxes.slice(place + 1)) {
          // A pixel or two of empty line height may touch.
          const apart = one.right <= other.left || other.right <= one.left || one.bottom - 2 <= other.top || other.bottom - 2 <= one.top;
          expect(apart, `${one.text} and ${other.text} overlap`).toBe(true);
        }
      }

      // Dollars a pixel are the same for every use of the savings.
      const drawn = await map.locator("path").evaluateAll((all) => {
        const widths: Record<string, number> = {};
        for (const one of all) widths[one.getAttribute("stroke")!] = (widths[one.getAttribute("stroke")!] ?? 0) + Number(one.getAttribute("stroke-width"));
        return widths;
      });
      await page.getByRole("button", { name: "Show table" }).first().click();
      const totals = await page.getByRole("region", { name: "How it spreads, as a table" }).locator("tr").last().locator("[data-num]").allInnerTexts();
      const dollars = totals.map((text) => Number(/[\d.,]+/.exec(text)![0].replaceAll(",", "")) * (text.includes("million") ? 1e6 : 1));
      const pixels = [1, 2, 3, 4, 5].map((series) => drawn[`var(--series-${series})`] ?? 0);
      const scale = Math.max(...pixels) / Math.max(...dollars);
      dollars.forEach((amount, place) => expect(Math.abs(pixels[place]! - amount * scale)).toBeLessThan(3));
    });
  }
}
