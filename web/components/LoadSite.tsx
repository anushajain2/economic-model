"use client";

import { useEffect } from "react";
import { useRipple } from "@/lib/store";

/** For pages that are mostly text: what the panel behind the numbers needs. */
export function LoadSite() {
  const { load, show, run } = useRipple();
  useEffect(() => {
    if (!run) void load().then((site) => show(site.presets[0]!.name)).catch(() => undefined);
  }, [load, show, run]);
  return null;
}
