"use client";

import { Num } from "./Num";
import { quarterLabel } from "@/lib/format";
import type { Result } from "@/lib/types";

/** What is counted, for results that aren't money or shares. */
const COUNTED: Record<string, string> = { ai_work: "jobs' worth", jobs: "jobs" };

/** Six results. The range is part of the headline, never a footnote. */
export function HeadlineTiles({ result, busy = false }: { result: Result; busy?: boolean }) {
  return (
    <ul className={`grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 ${busy ? "opacity-60" : ""}`} aria-busy={busy}>
      {result.tiles.map((tile) => {
        const shared = { id: tile.id, quarter: tile.quarter, unit: tile.unit, view: tile.view };
        return (
          <li key={tile.name} className="card" data-tile={tile.name}>
            <h3 className="text-sm font-medium text-ink-2">{tile.label}</h3>
            <p className="mt-1 text-2xl font-semibold tracking-tight">
              <Num {...shared} value={tile.central} per />
              {COUNTED[tile.name] && <span className="text-ink-2"> {COUNTED[tile.name]}</span>}
            </p>
            <p className="mt-1 text-sm">
              {tile.low !== null && tile.high !== null ? (
                <>
                  Likely <Num {...shared} value={tile.low} figures={2} /> to <Num {...shared} value={tile.high} figures={2} />
                </>
              ) : (
                "Working out the likely range…"
              )}
            </p>
            <p className="text-sm text-ink-2">
              {tile.outside
                ? "The middle value lies outside the range, because the uncertain inputs pull one way. Trust the range."
                : tile.view === "diff"
                  ? `By ${quarterLabel(result.scenario.start, tile.quarter)}, compared with no changes`
                  : <>In {quarterLabel(result.scenario.start, tile.quarter)}. Without the changes: <Num {...shared} view="baseline" value={tile.baseline} /></>}
            </p>
          </li>
        );
      })}
    </ul>
  );
}
