"use client";

import { useEffect, useState } from "react";
import { record } from "@/lib/analytics";
import { quarterLabel } from "@/lib/format";
import { useReducedMotion } from "@/lib/hooks";
import { useRipple } from "@/lib/store";

const WHOLE_STORY_MS = 15_000;

/** Play or scrub through the quarters. It starts by itself unless motion is unwelcome. */
export function Player({ autoplay = false }: { autoplay?: boolean }) {
  const { quarter, seek, run } = useRipple();
  const still = useReducedMotion();
  const last = (run?.values.quarters ?? 1) - 1;
  const [playing, setPlaying] = useState(false);
  const [begun, setBegun] = useState(false);
  if (autoplay && run && !begun) {
    setBegun(true);
    if (!still) setPlaying(true);
  }
  useEffect(() => {
    if (!playing) return;
    if (useRipple.getState().quarter >= last) seek(0);
    const timer = setInterval(() => {
      const next = useRipple.getState().quarter + 1;
      if (next <= last) seek(next);
      if (next >= last) {
        setPlaying(false);
        if (autoplay) record("preset_watched_15s");
      }
    }, WHOLE_STORY_MS / (last + 1));
    return () => clearInterval(timer);
  }, [playing, last, seek, autoplay]);
  if (!run) return null;
  const now = quarterLabel(run.scenario.start, quarter);
  return (
    <div className="flex items-center gap-3">
      <button type="button" className="button w-20" onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</button>
      <input
        type="range"
        className="min-w-0 grow accent-[var(--accent)]"
        min={0}
        max={last}
        value={quarter}
        aria-label="Quarter"
        aria-valuetext={now}
        onChange={(event) => {
          setPlaying(false);
          seek(Number(event.target.value));
        }}
      />
      <output className="w-20 text-right text-sm tabular-nums">{now}</output>
    </div>
  );
}
