/** The ripple map's flows, all from recorded numbers, in dollars a quarter. */

import type { Run } from "./store";

export interface Use {
  name: string;
  label: string;
  lands: string;
  /** The total across industries, and each industry's own part. */
  total: string;
  family: string;
  color: string;
}

export const USES_OF_SAVINGS: Use[] = [
  { name: "prices", label: "Lower prices", lands: "Everyone who buys", total: "savings.prices.total", family: "savings.prices.industry", color: "var(--series-1)" },
  { name: "kept", label: "Kept as profit", lands: "Owners, and tax on profit", total: "savings.kept.total", family: "savings.kept.industry", color: "var(--series-2)" },
  { name: "raises", label: "Raises", lands: "People still in their jobs", total: "savings.raises.total", family: "raises.industry", color: "var(--series-3)" },
  { name: "investment", label: "Investment", lands: "Equipment makers", total: "savings.investment.total", family: "investment.ai.industry", color: "var(--series-4)" },
  { name: "ai", label: "Paying for AI", lands: "Companies that supply AI", total: "ai_spending.total", family: "ai_spending.industry", color: "var(--series-5)" },
];

export interface Flow {
  industry: string; // an industry's code, or OTHERS
  use: Use;
  /** The most it reaches in any quarter, and its size in each. */
  most: number;
  byQuarter: number[];
}

export const OTHERS = "others";
const MOST_INDUSTRIES = 6;

/** Move labels apart until each has its room, as near to where they belong as possible. */
export function spread(middles: number[], room: number, height: number): number[] {
  const order = middles.map((_, place) => place).sort((a, b) => middles[a]! - middles[b]!);
  const placed = [...middles];
  let free = 0;
  for (const place of order) {
    placed[place] = Math.max(placed[place]!, free + room / 2);
    free = placed[place]! + room / 2;
  }
  let end = height;
  for (const place of order.reverse()) {
    placed[place] = Math.min(placed[place]!, end - room / 2);
    end = placed[place]! - room / 2;
  }
  return placed;
}

export function flowsOf({ values }: Run): { industries: string[]; flows: Flow[] } {
  const codes = values.members("savings.industry").map((id) => id.slice("savings.industry.".length));
  const of = (use: Use, code: string) => values.series(`${use.family}.${code}`, "diff").map((one) => Math.max(one, 0));
  const size = new Map(
    codes.map((code) => [code, USES_OF_SAVINGS.reduce((sum, use) => sum + (of(use, code).at(-1) ?? 0), 0)]),
  );
  const ranked = codes.filter((code) => size.get(code)! > 0).sort((a, b) => size.get(b)! - size.get(a)!);
  const shown = ranked.slice(0, MOST_INDUSTRIES);
  const rest = ranked.slice(MOST_INDUSTRIES);
  const add = (a: number[], b: number[]) => a.map((one, place) => one + b[place]!);
  const flows = USES_OF_SAVINGS.flatMap((use) => {
    const own = shown.map((code) => ({ industry: code, byQuarter: of(use, code) }));
    if (rest.length) own.push({ industry: OTHERS, byQuarter: rest.map((code) => of(use, code)).reduce(add) });
    return own.map((one) => ({ ...one, use, most: Math.max(...one.byQuarter) })).filter((one) => one.most > 0);
  });
  return { industries: rest.length ? [...shown, OTHERS] : shown, flows };
}
