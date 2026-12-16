"use client";

import { Num } from "./Num";
import { useRipple } from "@/lib/store";

/** The kept run next to the one on screen, and the difference between them. */
export function CompareView() {
  const { pinned, run, pin } = useRipple();
  if (!run) return null;
  if (!pinned) {
    return (
      <section className="card flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm">Keep these results, then change something to see both side by side.</p>
        <button type="button" className="button" onClick={() => pin(run)}>Keep to compare</button>
      </section>
    );
  }
  const rows = run.result.tiles.map((now, place) => ({ now, before: pinned.result.tiles[place]! }));
  return (
    <section className="card" data-view="compare">
      <div className="flex items-start justify-between gap-3">
        <h3>Side by side</h3>
        <button type="button" className="link text-sm" onClick={() => pin(null)}>Stop comparing</button>
      </div>
      <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Side by side, as a table">
        <table className="data-table">
          <thead>
            <tr>
              <th scope="col">Result</th>
              <th scope="col" className="right">{pinned.scenario.label} (kept)</th>
              <th scope="col" className="right">{run.scenario.label} (on screen)</th>
              <th scope="col" className="right">Difference</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ now, before }) => {
              const shared = { id: now.id, quarter: now.quarter, unit: now.unit, view: now.view };
              return (
                <tr key={now.name}>
                  <th scope="row">{now.label}</th>
                  <td className="right"><Num {...shared} quarter={before.quarter} value={before.central} note="in the results you kept" /></td>
                  <td className="right"><Num {...shared} value={now.central} /></td>
                  <td className="right"><Num {...shared} view="diff" value={now.central - before.central} note="is the difference between the two sets of results" /></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-sm text-ink-2">
        {pinned.scenario.label === run.scenario.label && pinned.result.hash === run.result.hash
          ? "Both columns show the same scenario. Change something to compare."
          : "These are middle values. Small differences can be luck, so check the likely ranges too."}
      </p>
    </section>
  );
}
