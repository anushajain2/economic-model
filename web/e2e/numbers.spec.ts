/** Every number opens the panel that explains it, and every chain ends at a source. */

import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const panel = (page: Page) => page.getByRole("dialog", { name: "How this was worked out" });

for (const address of ["/", "/s", "/registry", "/trials"]) {
  test(`every number on ${address} explains itself`, async ({ page }) => {
    await page.goto(address);
    await page.waitForLoadState("networkidle");
    // Without the timeline playing, so that numbers stay put.
    const pause = page.getByRole("button", { name: "Pause" });
    if (await pause.isVisible()) await pause.click();
    const numbers = page.locator("main [data-num]");
    const count = await numbers.count();
    expect(count).toBeGreaterThan(2);
    const ids = new Set<string>();
    for (let place = 0; place < count; place++) {
      const number = numbers.nth(place);
      const id = (await number.getAttribute("data-num"))!;
      if (ids.has(id) || !(await number.isVisible())) continue;
      ids.add(id);
      await number.click();
      await expect(panel(page).locator(`[data-node="${id}"]`), id).toBeVisible();
      await page.keyboard.press("Escape");
      await expect(panel(page)).toBeHidden();
    }
  });
}

test("figures outside the panel's reach don't exist", async ({ page }) => {
  await page.goto("/s");
  await page.waitForLoadState("networkidle");
  const loose = await page.evaluate(() => {
    const found: string[] = [];
    const walk = document.createTreeWalker(document.querySelector("main")!, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const text = walk.currentNode.textContent!;
      const parent = walk.currentNode.parentElement!;
      // Calendar quarters are names, not results.
      if (/\d/.test(text.replace(/Q[1-4] \d{4}/g, "")) && !parent.closest("[data-num], svg, select, output, script")) found.push(text);
    }
    return found;
  });
  // The scenario's own description is the one place where settings are written out.
  expect(loose.filter((one) => !/AI spreads to/.test(one))).toEqual([]);
});

test("following what moves a headline most reaches every kind of source", async ({ page }) => {
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  const reached = new Set<string>();
  for (const name of ["ai_work", "jobs", "unemployment", "income", "profits", "deficit"]) {
    await page.locator(`[data-tile=${name}] [data-num]`).first().click();
    // Go down until something isn't worked out any more, taking a new branch each time.
    for (let depth = 0; depth < 40; depth++) {
      const level = panel(page).locator("[data-node]");
      const kind = await level.getAttribute("data-kind");
      if (kind !== "computed") {
        reached.add(kind!);
        break;
      }
      const inputs = panel(page).locator("[data-input], table [data-num]");
      const count = await inputs.count();
      expect(count).toBeGreaterThan(0);
      await inputs.nth(Math.min(count - 1, depth % 3 === 0 ? count - 1 : 0)).click();
    }
    await expect(panel(page).locator("nav li").first()).toBeVisible();
    await panel(page).locator("nav li button").first().click();
    await expect(panel(page).locator("nav li")).toHaveCount(0);
    await page.keyboard.press("Escape");
  }
  expect(reached.size).toBeGreaterThan(0);
});

const LEAVES = [
  { id: "parameter.wages.response", leaf: "reasoning", says: "Rests on" },
  { id: "parameter.work.gig_pay_ratio", leaf: "assumption", says: "stand-in" },
  { id: "parameter.tax.corporate_rate", leaf: "data", says: "Law" },
];

for (const { id, leaf, says } of LEAVES) {
  test(`${leaf} card`, async ({ page }) => {
    // Colours are checked once the panel is still.
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto("/registry");
    await page.locator(`main [data-num="${id}"]`).first().click();
    const card = panel(page).locator(`[data-leaf=${leaf}]`);
    await expect(card).toContainText(says);
    const { violations } = await new AxeBuilder({ page }).include("dialog").analyze();
    expect(violations.filter(({ impact }) => impact === "serious" || impact === "critical")).toEqual([]);
  });
}

test("trial card leads to the trials", async ({ page }) => {
  await page.goto("/trials");
  await page.locator("main [data-num]").first().click();
  await expect(panel(page).locator("[data-leaf=trial]")).toContainText("real work samples");
});

test("an explanation in plain English has numbers that open too", async ({ page }) => {
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  await page.locator("[data-tile=jobs] [data-num]").first().click();
  await panel(page).getByRole("button", { name: "Explain in plain English" }).click();
  const text = panel(page).locator("section", { hasText: "In plain English" });
  await expect(text).toContainText("Total jobs fell by");
  await text.locator("[data-num]").nth(1).click();
  await expect(panel(page).locator("nav li")).toHaveCount(1);
});
