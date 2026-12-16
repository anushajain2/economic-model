/** Every page, on a computer and on a phone. */

import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import type { Site, TrialActivity } from "@/lib/types";

const read = (name: string) => JSON.parse(readFileSync(`public/data/${name}`, "utf8")) as unknown;
const site = read("site.json") as Site;
const [activity] = read("trials.json") as TrialActivity[];
const token = site.presets.at(-1)!.token;
const PAGES = ["/", "/s", `/s/${token}`, "/job", "/households", "/trials", `/trials/${activity!.code}`, "/checks", "/methodology", "/registry", `/embed/${token}`];

for (const address of PAGES) {
  test(`${address.slice(0, 24)} loads, fits and can be used by everyone`, async ({ page }) => {
    const problems: string[] = [];
    page.on("pageerror", (error) => problems.push(error.message));
    page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
    await page.goto(address);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await page.waitForLoadState("networkidle");

    const [content, screen] = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
    expect(content, "the page is wider than the screen").toBeLessThanOrEqual(screen!);

    const { violations } = await new AxeBuilder({ page }).analyze();
    const serious = violations.filter(({ impact }) => impact === "serious" || impact === "critical");
    expect(serious.map(({ id, nodes }) => `${id}: ${nodes.map((one) => one.html.slice(0, 160)).join(" | ")}`)).toEqual([]);

    const text = await page.locator("body").innerText();
    expect(text).not.toMatch(/\bNaN\b|undefined|\[object|Infinity/);
    if (!/checks|registry/.test(address)) expect(text).toContain("made");
    expect(problems).toEqual([]);
  });
}

test("a page that doesn't exist says so", async ({ page }) => {
  const answer = await page.goto("/nowhere");
  expect(answer?.status()).toBe(404);
  await expect(page.getByText("This page doesn't exist")).toBeVisible();
});

test("a broken link is explained", async ({ page }) => {
  await page.goto("/s/not-a-scenario");
  await expect(page.getByRole("heading", { name: "This link doesn't work" })).toBeVisible();
});
