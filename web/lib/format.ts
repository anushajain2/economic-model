/** The only place where numbers become text. The rules match the engine's. */

import type { Tile } from "./types";

export const CENTRAL_FIGURES = 3;
export const RANGE_FIGURES = 2;

const LARGE: [number, string][] = [
  [1e12, "trillion"],
  [1e9, "billion"],
  [1e6, "million"],
];
const PERIODS: Record<string, string> = {
  "dollars per quarter": "a quarter",
  "dollars per month": "a month",
  "dollars per week": "a week",
  "hours per quarter": "a quarter",
};
const SUFFIXES: Record<string, string> = {
  "hours per quarter": " hours",
  weeks: " weeks",
  quarters: " quarters",
  years: " years",
};

export function formatNumber(value: number, figures = CENTRAL_FIGURES): string {
  if (value === 0 || !Number.isFinite(value)) return "0";
  const rounded = Number(value.toPrecision(figures));
  const [scale, word] = LARGE.find(([size]) => Math.abs(rounded) >= size) ?? [1, ""];
  const scaled = rounded / scale;
  const decimals = Math.max(0, figures - 1 - Math.floor(Math.log10(Math.abs(scaled))));
  const text = scaled.toLocaleString("en-US", { maximumFractionDigits: Math.min(decimals, 20) });
  return (word ? `${text} ${word}` : text).replace("-", "−");
}

export interface Style {
  figures?: number;
  /** A change is written with its sign, and changes in shares as percentage points. */
  change?: boolean;
  /** Leave the sign out, where a word gives the direction. */
  unsigned?: boolean;
}

export function format(value: number, unit: string | null, style: Style = {}): string {
  const { figures = CENTRAL_FIGURES, change = false, unsigned = false } = style;
  const size = unsigned ? Math.abs(value) : value;
  const plus = change && !unsigned && value > 0 ? "+" : "";
  if (unit?.startsWith("dollars")) {
    return `${size < 0 ? "−" : plus}$${formatNumber(Math.abs(size), figures)}`;
  }
  if (unit === "fraction") {
    return `${plus}${formatNumber(size * 100, figures)}${change ? " points" : "%"}`;
  }
  if (unit === "index, base year = 1") {
    return change
      ? `${plus}${formatNumber(size * 100, figures)}%`
      : `${formatNumber(size * 100, figures)}% of the base-year price`;
  }
  return `${plus}${formatNumber(size, figures)}${SUFFIXES[unit ?? ""] ?? ""}`;
}

/** "a quarter" for money and hours counted by the quarter. */
export function period(unit: string | null): string {
  return PERIODS[unit ?? ""] ?? "";
}

/** Short enough for an axis: 1.2M, 40%, $3B. */
export function axis(value: number, unit: string | null): string {
  const size = unit === "fraction" || unit === "index, base year = 1" ? value * 100 : value;
  const text = Math.abs(size).toLocaleString("en-US", {
    notation: Math.abs(size) >= 1e4 ? "compact" : "standard",
    maximumFractionDigits: 2,
  });
  const sign = size < 0 ? "−" : "";
  const percent = size !== value || unit === "fraction" ? "%" : "";
  return `${sign}${unit?.startsWith("dollars") ? "$" : ""}${text}${percent}`;
}

/** The calendar quarter a run has reached: "Q3 2028". */
export function quarterLabel(start: string, quarter: number): string {
  const match = /^(\d{4})Q([1-4])$/.exec(start);
  if (!match) return "";
  const total = Number(match[2]) - 1 + quarter;
  return `Q${(total % 4) + 1} ${Number(match[1]) + Math.floor(total / 4)}`;
}

/** What is counted, for headlines that aren't money or shares. */
export const COUNTED: Record<string, string> = { ai_work: "jobs' worth", jobs: "jobs" };

/** "+$1.2 million a quarter" and its likely range, as the tiles show them. */
export function tileRow(tile: Tile): { label: string; value: string; range?: string } {
  const style = { change: tile.view === "diff" };
  const end = (value: number) => format(value, tile.unit, { ...style, figures: RANGE_FIGURES });
  return {
    label: tile.label,
    value: `${format(tile.central, tile.unit, style)} ${COUNTED[tile.name] ?? period(tile.unit)}`.trim(),
    ...(tile.low !== null && tile.high !== null ? { range: `Likely ${end(tile.low)} to ${end(tile.high)}` } : {}),
  };
}
