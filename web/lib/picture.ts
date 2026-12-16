/** The layout of every picture, shared by the one the app makes and the ones links get. */

import { wrap } from "./wrap";

export const WIDTH = 1200;
export const HEIGHT = 630;
const SIDE = 64;
const GAP = 24;
const COLUMNS = 3;
const MOST_ROWS = 6;
const MOST_SETTINGS = 8;

export interface Picture {
  title: string;
  rows: { label: string; value: string; range?: string }[];
  settings: string[];
  note: string;
}

export interface Piece {
  text: string;
  x: number;
  y: number; // of the line the letters stand on
  size: number;
  bold: boolean;
  /** Softer ink, for labels. */
  soft: boolean;
}

/** How wide a text is, in pixels. */
export type Measure = (text: string, size: number, bold: boolean) => number;

export function layout({ title, rows, settings, note }: Picture, measure: Measure): Piece[] {
  const pieces: Piece[] = [];
  const add = (text: string, x: number, y: number, size: number, look: { bold?: boolean; soft?: boolean } = {}) =>
    pieces.push({ text, x, y, size, bold: look.bold ?? false, soft: look.soft ?? false });
  const lines = (text: string, size: number, bold: boolean, width: number) =>
    wrap(text, (line) => measure(line, size, bold) <= width).slice(0, 2);
  const whole = WIDTH - 2 * SIDE;

  add("Ripple", SIDE, 76, 26, { bold: true, soft: true });
  const size = measure(title, 46, true) <= whole ? 46 : 36;
  let y = 84;
  for (const line of lines(title, size, true, whole)) add(line, SIDE, (y += size + 6), size, { bold: true });
  y += 54;

  if (rows.length) {
    const column = whole / COLUMNS;
    for (let start = 0; start < Math.min(rows.length, MOST_ROWS); start += COLUMNS) {
      const across = rows.slice(start, start + COLUMNS);
      const labels = across.map(({ label }) => lines(label, 20, false, column - GAP));
      const below = y + (Math.max(...labels.map((one) => one.length)) - 1) * 24;
      across.forEach(({ value, range }, place) => {
        const x = SIDE + place * column;
        // Short labels sit right above their numbers.
        const top = below - (labels[place]!.length - 1) * 24;
        labels[place]!.forEach((line, i) => add(line, x, top + i * 24, 20, { soft: true }));
        // A long amount is made smaller rather than run into the next one.
        const fits = Math.min(34, (34 * (column - GAP)) / measure(value, 34, true));
        add(value, x, below + 42, Math.floor(fits), { bold: true });
        if (range) add(range, x, below + 70, 19);
      });
      y = below + 122;
    }
    const foot = lines(settings.join(" · "), 19, false, whole);
    foot.forEach((line, i) => add(line, SIDE, HEIGHT - 84 + (i - foot.length + 1) * 26, 19, { soft: true }));
  } else {
    for (const line of settings.flatMap((one) => lines(one, 28, false, whole)).slice(0, MOST_SETTINGS)) {
      add(line, SIDE, y, 28);
      y += 42;
    }
  }
  add(note, SIDE, HEIGHT - 44, rows.length ? 19 : 26, { bold: true });
  return pieces;
}
