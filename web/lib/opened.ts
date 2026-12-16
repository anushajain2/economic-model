"use client";

import { useEffect, useState } from "react";
import { useLastPart } from "./hooks";
import { useRipple } from "./store";

/**
 * Show the scenario in the page's address, or else whatever is on screen already, or else the
 * first preset.
 */
export function useOpened(): "opening" | "open" | "broken" {
  const token = useLastPart();
  const [state, setState] = useState<"opening" | "open" | "broken">("opening");
  useEffect(() => {
    if (token === null) return;
    const { open, load, show, scenario } = useRipple.getState();
    const work = token
      ? open(token)
      : scenario
        ? Promise.resolve(true)
        : load().then((site) => show(site.presets[0]!.name)).then(() => true);
    work.then(
      (found) => setState(found ? "open" : "broken"),
      () => setState("broken"),
    );
  }, [token]);
  return state;
}
