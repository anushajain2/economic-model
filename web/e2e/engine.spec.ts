/** What visitors do: change settings, share, compare, look up a job and a household. */

import { expect, test, type Page } from "@playwright/test";

const SLOW = { timeout: 180_000 }; // a full set of runs, on a slow computer
const jobs = (page: Page) => page.locator("[data-tile=jobs]");
const shown = async (page: Page) => (await page.locator("[data-tile]").allInnerTexts()).join("\n");
const finished = (page: Page) => expect(page.locator("main progress")).toHaveCount(0, SLOW);
const spread = (page: Page) => page.getByLabel("How far AI spreads", { exact: true });

async function custom(page: Page): Promise<void> {
  await spread(page).fill("0.5");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Your scenario");
  // First the middle values, then ranges.
  await expect(jobs(page)).toContainText("Working out the likely range", SLOW);
  await finished(page);
  await expect(jobs(page)).toContainText("Likely");
}

test("changing a setting runs the model, and its link opens the same results", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.goto("/s");
  await expect(jobs(page)).toContainText("Likely");
  const before = await shown(page);
  await custom(page);
  const after = await shown(page);
  expect(after).not.toBe(before);

  await page.getByRole("button", { name: "Copy link" }).click();
  await expect(page.getByText("Link copied.")).toBeVisible();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  expect(link).toContain("/s/");
  const other = await context.newPage();
  await other.goto(link);
  await expect(jobs(other)).toContainText("Likely", SLOW);
  await finished(other);
  expect(await shown(other)).toBe(after);
  await other.close();

  // Back to a ready-made one at once.
  await page.getByLabel("Start from a question").selectOption("what_ai_can_do");
  await expect(jobs(page)).toContainText("Likely");
  expect(await shown(page)).toBe(before);
});

test("two runs can be seen side by side", async ({ page }) => {
  await page.goto("/s");
  await page.getByRole("button", { name: "Keep to compare" }).click();
  const table = page.locator("[data-view=compare]");
  await expect(table).toContainText("Both columns show the same scenario");
  await page.getByLabel("Raise the corporate tax").check();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("The AI dividend");
  await expect(table).not.toContainText("Both columns show the same scenario");
  await expect(table.getByRole("columnheader", { name: "AI does what it already can (kept)" })).toBeVisible();
  await expect(table.getByRole("row")).toHaveCount(7);
});

test("a job is confirmed before it is shown, and policies can be taken away", async ({ page }) => {
  await page.goto("/job");
  await page.getByLabel("Your job title").fill("clark");
  const show = page.getByRole("button", { name: "Yes, show this occupation" });
  await expect(show).toBeDisabled();
  await page.getByRole("radio", { name: "Clerks (made up)" }).check();
  await show.click();
  const card = page.locator("[data-job=Clerks]");
  await expect(card).toContainText("Working time today's AI could save");
  await expect(card).toContainText("Where people in this occupation most often move");
  expect(await card.innerText()).not.toMatch(/\byou will\b|\bwill lose\b/i);
  await page.getByLabel("In this scenario").selectOption("ai_dividend");
  await card.getByRole("button", { name: "Compare without the policies" }).click();
  await expect(card.locator("[data-without-policies]")).toContainText("Without the policies", SLOW);
});

test("households like one described, and one of them followed", async ({ page }) => {
  await page.goto("/households");
  await page.locator("select[name=tenure]").selectOption({ label: "Rents" });
  await page.locator("select[name=state]").selectOption({ label: "Ohio" });
  await page.getByRole("button", { name: "Show households like this" }).click();
  const answer = page.locator("[data-answer=households]");
  await expect(answer).toContainText("A typical budget", SLOW);
  await expect(answer).toContainText("Main earners who were laid off");
  await answer.getByRole("button", { name: "Follow one household" }).click();
  await expect(page.locator("[data-answer=follow] tbody tr")).toHaveCount(20, SLOW);
});

test("ready-made results need no simulator", async ({ browser }) => {
  // Requests that a service worker answers can't be blocked from here.
  const page = await browser.newPage({ serviceWorkers: "block" });
  await page.route(/pyodide|\/workers\//, (route) => route.abort());
  await page.goto("/s");
  await expect(jobs(page)).toContainText("Likely");
  await spread(page).fill("0.5");
  await expect(page.getByText("The simulator can't start in this browser")).toBeVisible();
  await page.getByLabel("Start from a question").selectOption("lean_and_profitable");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Lean and profitable");
  await expect(jobs(page)).toContainText("Likely");
  await page.close();
});

test("people who prefer no motion get none", async ({ browser }) => {
  const page = await browser.newPage({ reducedMotion: "reduce" });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Play" })).toBeVisible();
  await expect(page.getByLabel("Quarter")).toHaveAttribute("aria-valuetext", "Q4 2031");
  await page.close();
});

test("a second visit works without the network", async ({ page, context }) => {
  await page.goto("/");
  await page.evaluate(() => navigator.serviceWorker.ready.then(() => undefined));
  await page.reload();
  await page.waitForLoadState("networkidle");
  await context.setOffline(true);
  await page.reload();
  await expect(jobs(page)).toContainText("Likely");
  await context.setOffline(false);
});

test("the simulator starts and answers in time", async ({ page }) => {
  await page.goto("/s");
  await expect(jobs(page)).toContainText("Likely");
  const since = async (start: number) => (await page.evaluate(() => performance.now())) - start;
  let start = await page.evaluate(() => performance.now());
  await spread(page).fill("0.5");
  await expect(page.getByText("Running your scenario…")).toBeVisible();
  const ready = await since(start);
  await expect(jobs(page)).toContainText("Working out the likely range");
  const middle = (await since(start)) - ready;
  await finished(page);
  start = await since(start);
  process.stdout.write(`simulator ready ${Math.round(ready)} ms, middle values ${Math.round(middle)} ms, everything ${Math.round(start)} ms\n`);
  expect(ready).toBeLessThan(10_000);
  expect(middle).toBeLessThan(5_000);
});
