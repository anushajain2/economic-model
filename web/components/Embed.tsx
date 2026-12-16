"use client";

import { HeadlineTiles } from "./HeadlineTiles";
import { Pending } from "./Pending";
import { Player } from "./Player";
import { RippleMap } from "./RippleMap";
import { MadeUp } from "./Shell";
import { useOpened } from "@/lib/opened";
import { linkTo, useRipple } from "@/lib/store";

/** The main results of one scenario, for other people's pages. */
export function Embed() {
  const state = useOpened();
  const { run } = useRipple();
  if (state === "broken") return <p className="p-4">This scenario can&apos;t be shown.</p>;
  return (
    <main className="space-y-3 p-3">
      <MadeUp />
      {run ? (
        <>
          <h1 className="text-xl!">{run.scenario.label}</h1>
          <HeadlineTiles result={run.result} />
          <Player />
          <RippleMap run={run} />
          <p className="text-sm text-ink-2">
            A simulation of assumptions, not a forecast. <a className="link" href={linkTo(run.scenario)} target="_blank" rel="noopener">Open in Ripple</a>
          </p>
        </>
      ) : (
        <Pending />
      )}
    </main>
  );
}
