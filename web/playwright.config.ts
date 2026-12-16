import { defineConfig } from "@playwright/test";

const PORT = 4174;

export default defineConfig({
  testDir: "e2e",
  // The engine uses several processors itself, so few visits run at once.
  workers: 2,
  timeout: 420_000,
  expect: { timeout: 15_000 },
  forbidOnly: Boolean(process.env.CI),
  reporter: process.env.CI ? [["list"], ["github"]] : "list",
  use: {
    baseURL: `http://localhost:${PORT}`,
    trace: "retain-on-failure",
    // A browser that is on the computer already, if Playwright's own isn't installed.
    launchOptions: { executablePath: process.env.CHROMIUM || undefined },
  },
  projects: [
    { name: "computer", use: { viewport: { width: 1280, height: 800 } } },
    {
      name: "phone",
      use: { viewport: { width: 375, height: 812 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true },
      testMatch: /pages|budgets/,
    },
  ],
  webServer: { command: "node scripts/serve.mjs", env: { PORT: String(PORT) }, port: PORT, reuseExistingServer: false },
});
