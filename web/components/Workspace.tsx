"use client";

import { useEffect, useState } from "react";
import { CompareView } from "./CompareView";
import { HeadlineTiles } from "./HeadlineTiles";
import { Lenses } from "./Lenses";
import { Player } from "./Player";
import { RippleMap } from "./RippleMap";
import { ScenarioBuilder } from "./ScenarioBuilder";
import { ShareMenu } from "./ShareMenu";
import { MadeUp } from "./Shell";
import { Frame, Pending } from "./Pending";
import { useOpened } from "@/lib/opened";
import { settings } from "@/lib/scenario";
import { useRipple } from "@/lib/store";
import { describe } from "@/lib/words";

/** Any scenario: its settings, its results and what lies behind them. */
export function Workspace() {
  const state = useOpened();
  const { run, scenario, site, progress, engine } = useRipple();
  const [open, setOpen] = useState(false);
  useEffect(() => {
    // On a phone the controls cover the page, so the page behind must not scroll.
    document.body.style.overflow = open ? "hidden" : "";
    return () => {
      document.body.style.overflow = "";
    };
  }, [open]);
  if (state === "broken") {
    return (
      <Frame title="This link doesn't work">
        <p>It may have been cut short when it was copied. <a className="link" href="/s">Start from a ready-made question instead.</a></p>
      </Frame>
    );
  }
  const names = (kind: string, code: string) => site?.keys[kind]?.find((one) => one.code === code)?.label ?? code;
  // Results of the settings before the last change stay on screen, dimmed, until new ones are there.
  const stale = run !== null && scenario !== null && settings(run.scenario) !== settings(scenario);
  const busy = stale && (progress !== null || engine === "loading" || engine === "ready");
  return (
    <>
      <MadeUp />
      <div className="grid gap-6 lg:grid-cols-[21rem_minmax(0,1fr)]">
        <aside
          aria-label="Settings"
          className={open ? "fixed inset-0 z-10 overflow-y-auto bg-page p-4" : "hidden lg:block"}
          onKeyDown={(event) => event.key === "Escape" && setOpen(false)}
        >
          {open && <button type="button" className="button button-main sticky top-0 z-10 mb-3 w-full" onClick={() => setOpen(false)}>Show the results</button>}
          <ScenarioBuilder />
        </aside>
        <div className="min-w-0 space-y-4">
          <header>
            <h1 className="text-3xl!">{scenario?.label ?? "Loading…"}</h1>
            {scenario && (
              <details className="mt-2 text-sm text-ink-2">
                <summary className="cursor-pointer">What this scenario sets</summary>
                <ul className="mt-2 list-disc pl-5">{describe(scenario, names).map((one) => <li key={one}>{one}</li>)}</ul>
              </details>
            )}
          </header>
          <button type="button" className="button button-main w-full lg:hidden" onClick={() => setOpen(true)}>Change the settings</button>
          {run && site ? (
            <>
              <HeadlineTiles result={run.result} busy={busy} />
              <Player />
              <RippleMap run={run} />
              <Lenses run={run} />
              <CompareView />
              <ShareMenu run={run} site={site} />
            </>
          ) : (
            <Pending />
          )}
        </div>
      </div>
    </>
  );
}
