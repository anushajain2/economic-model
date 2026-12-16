import { expect, it } from "vitest";
import { tileRow } from "@/lib/format";
import { HEIGHT, layout, WIDTH, type Picture } from "@/lib/picture";
import { result, site } from "./data";

const measure = (text: string, size: number) => text.length * size * 0.56;
const rows = result(site.presets[0]!.name).tiles.map(tileRow);
const long = "Occupational therapists and everyone who works with them every day of the year ".repeat(2).trim();

it.each<[string, Picture]>([
  ["a preset", { title: "AI does what it already can", rows, settings: ["AI spreads to 100%"], note: "Not a forecast." }],
  ["long words everywhere", { title: long, rows: rows.map((row) => ({ ...row, label: long, value: "+$123.45 million a quarter" })), settings: Array(9).fill(long), note: "Not a forecast." }],
  ["settings only", { title: long, rows: [], settings: Array(9).fill(long), note: "Run it yourself" }],
])("nothing overlaps or leaves the picture: %s", (_, picture) => {
  const boxes = layout(picture, measure).map(({ text, x, y, size, bold }) => ({
    text, left: x, right: x + measure(text, size), top: y - 0.75 * size, bottom: y + 0.2 * size, bold,
  }));
  for (const [place, one] of boxes.entries()) {
    expect(one.right, one.text).toBeLessThanOrEqual(WIDTH);
    expect(one.bottom, one.text).toBeLessThanOrEqual(HEIGHT);
    for (const other of boxes.slice(place + 1)) {
      const apart = one.right <= other.left || other.right <= one.left || one.bottom <= other.top || other.bottom <= one.top;
      expect(apart, `${one.text} and ${other.text}`).toBe(true);
    }
  }
});
