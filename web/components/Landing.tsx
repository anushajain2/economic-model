"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { HeadlineTiles } from "./HeadlineTiles";
import { Player } from "./Player";
import { RippleMap } from "./RippleMap";
import { MadeUp } from "./Shell";
import { useRipple } from "@/lib/store";
import type { Preset, Result } from "@/lib/types";

interface Props {
  first: Result;
  presets: Pick<Preset, "name" | "label" | "question" | "token">[];
}

/** The front page. The results are already in the page, so they show before anything loads. */
export function Landing({ first, presets }: Props) {
  const { run, show } = useRipple();
  const [failed, setFailed] = useState(false);
  const name = first.scenario.scenario;
  useEffect(() => {
    if (useRipple.getState().run?.preset !== name) show(name).catch(() => setFailed(true));
  }, [name, show]);
  const ready = run?.preset === name ? run : null;
  return (
    <>
      <MadeUp placeholder={first.placeholder} />
      <h1>What happens if AI does the work it already can?</h1>
      <p className="mt-3 max-w-2xl text-lg text-ink-2">
        Follow one change through the economy: companies save money, prices and jobs move, and households and the government feel it.
      </p>
      <div className="mt-6"><HeadlineTiles result={first} /></div>
      <p className="mt-3 text-sm text-ink-2">A simulation of assumptions, not a forecast. Every number is clickable.</p>
      <div className="mt-5 flex flex-wrap gap-3">
        <Link href="/job" className="button button-main">Check your job</Link>
        <Link href="/s" className="button">Change the scenario</Link>
      </div>
      <section className="mt-8 min-h-[34rem] space-y-3">
        {ready ? (
          <>
            <Player autoplay />
            <RippleMap run={ready} />
          </>
        ) : (
          <p className="card text-sm text-ink-2">{failed ? "The map can't be loaded. Check your connection and reload." : "Loading the map…"}</p>
        )}
      </section>
      <section className="mt-8">
        <h2>Other questions</h2>
        <ul className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {presets.filter((one) => one.name !== name).map((one) => (
            <li key={one.name}>
              <a href={`/s/${one.token}`} className="card block h-full hover:border-accent">
                <span className="font-semibold">{one.label}</span>
                <span className="mt-1 block text-sm text-ink-2">{one.question}</span>
              </a>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
