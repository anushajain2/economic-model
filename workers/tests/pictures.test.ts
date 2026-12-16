import { writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Miniflare } from "miniflare";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { tileRow } from "../../web/lib/format";
import { toToken } from "../../web/lib/scenario";
import type { Scenario } from "../../web/lib/types";
import { pictureOf, preview } from "../og-image/src/describe";
import { draw } from "../og-image/src/picture";
import { FOLDER, pictures, SITE } from "./service";

const first = preview.presets[0]!;
const measure = (text: string, size: number) => text.length * size * 0.55;
const custom: Scenario = { ...first.scenario, label: "Buy <b>this</b>", ai: { ...first.scenario.ai, spread: 0.35 } };
let service: Miniflare;

beforeAll(async () => { service = await pictures("<html><head><title>Ripple</title></head><body></body></html>"); });
afterAll(() => service.dispose());
const get = (path: string, method = "GET") => service.dispatchFetch(`https://ripple.test${path}`, { method });

describe("a ready-made scenario's picture", () => {
  it.each(preview.presets)("holds the headline numbers of $name", ({ scenario, label, tiles }) => {
    const picture = pictureOf(toToken(scenario))!;
    const drawn = draw(picture, measure);
    expect(picture.title).toBe(label);
    for (const tile of tiles) {
      const { value, range } = tileRow(tile);
      expect(drawn).toContain(value.replace("'", "&#39;"));
      expect(drawn).toContain(range);
    }
    expect(drawn).toContain("Not a forecast");
    expect(drawn).toContain("Made-up example economy");
  });
});

describe("anyone else's", () => {
  it("has settings and no results", () => {
    const picture = pictureOf(toToken(custom))!;
    expect(picture.rows).toEqual([]);
    const drawn = draw(picture, measure);
    expect(drawn).toContain("AI spreads to 35%");
    expect(drawn).toContain("Run it yourself");
    for (const tile of first.tiles) expect(drawn).not.toContain(tileRow(tile).value);
    // Nor anything that the link's writer wrote.
    expect(drawn).not.toContain("Buy");
  });

  it("isn't drawn unless the engine would run it", async () => {
    const wild = { ...custom, ai: { ...custom.ai, spread: 9999 } };
    expect(pictureOf(toToken(wild))).toBeNull();
    expect((await get(`/og/${toToken(wild)}.png`)).status).toBe(404);
    expect((await get("/og/nothing.png")).status).toBe(404);
  });
});

describe("the service", () => {
  it.each([["preset", first.scenario], ["custom", custom]])("draws a %s", async (name, scenario) => {
    const answer = await get(`/og/${toToken(scenario)}.png`);
    const content = Buffer.from(await answer.arrayBuffer());
    expect([answer.status, answer.headers.get("content-type")]).toEqual([200, "image/png"]);
    expect(content.subarray(1, 4).toString()).toBe("PNG");
    expect([content.readUInt32BE(16), content.readUInt32BE(20)]).toEqual([1200, 630]);
    writeFileSync(join(FOLDER, "build", `${name}.png`), content);
  });

  it("points a shared page to its picture", async () => {
    const token = toToken(custom);
    const text = await (await get(`/s/${token}`)).text();
    expect(text).toContain(`<meta property="og:image" content="${SITE}/og/${token}.png">`);
    expect(text).toContain("<title>Ripple</title>");
    expect(text).not.toContain("Buy");
  });

  it("leaves a broken link's page as it is, and does nothing else", async () => {
    expect(await (await get("/s/broken")).text()).not.toContain("og:image");
    expect((await get("/")).status).toBe(404);
    expect((await get("/og/x.png", "POST")).status).toBe(405);
  });
});
