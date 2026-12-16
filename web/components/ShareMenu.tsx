"use client";

import { useState } from "react";
import { record } from "@/lib/analytics";
import { format, period, RANGE_FIGURES } from "@/lib/format";
import { draw, share } from "@/lib/image";
import { toToken } from "@/lib/scenario";
import type { Run } from "@/lib/store";
import type { Site, Tile } from "@/lib/types";
import { describe } from "@/lib/words";

/** "+$1.2 million a quarter" and its likely range, as the tiles show them. */
function row(tile: Tile) {
  const style = { change: tile.view === "diff" };
  const end = (value: number) => format(value, tile.unit, { ...style, figures: RANGE_FIGURES });
  return {
    label: tile.label,
    value: `${format(tile.central, tile.unit, style)} ${period(tile.unit)}`.trim(),
    ...(tile.low !== null && tile.high !== null ? { range: `Likely ${end(tile.low)} to ${end(tile.high)}` } : {}),
  };
}

export function ShareMenu({ run, site }: { run: Run; site: Site }) {
  const [said, setSaid] = useState("");
  const link = () => `${location.origin}/s/${toToken(run.scenario)}`;
  const names = (kind: string, code: string) => site.keys[kind]?.find((one) => one.code === code)?.label ?? code;
  const copy = async (text: string, done: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setSaid(done);
    } catch {
      setSaid(text);
    }
  };
  return (
    <section className="card">
      <h3>Share</h3>
      <div className="mt-3 flex flex-wrap gap-2">
        <button type="button" className="button" onClick={() => { record("share_link"); void copy(link(), "Link copied. It opens exactly these settings."); }}>Copy link</button>
        <button
          type="button"
          className="button"
          onClick={() => {
            record("share_image");
            const note = `${run.result.placeholder ? "Made-up example economy. " : ""}A simulation of assumptions, not a forecast.`;
            void draw({ title: run.scenario.label, rows: run.result.tiles.map(row), settings: describe(run.scenario, names), note })
              .then((picture) => share(picture, "ripple"))
              .then(() => setSaid("Image made."), () => setSaid("The image can't be made in this browser."));
          }}
        >
          Make an image
        </button>
        <button
          type="button"
          className="button"
          onClick={() => {
            record("embed_copied");
            const address = link().replace("/s/", "/embed/");
            void copy(`<iframe src="${address}" title="Ripple: ${run.scenario.label}" width="100%" height="640" style="border:0" loading="lazy"></iframe>`, "Embed code copied.");
          }}
        >
          Copy embed code
        </button>
      </div>
      <p role="status" className="mt-2 text-sm break-all text-ink-2">{said}</p>
    </section>
  );
}
