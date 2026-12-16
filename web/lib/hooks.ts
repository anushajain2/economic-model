"use client";

import { useEffect, useState, useSyncExternalStore, type RefObject } from "react";

/** The element's width in pixels, 0 until it is on the page. */
export function useWidth(place: RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const element = place.current;
    if (!element) return;
    const watcher = new ResizeObserver(([entry]) => setWidth(Math.floor(entry!.contentRect.width)));
    watcher.observe(element);
    return () => watcher.disconnect();
  }, [place]);
  return width;
}

const MOTION = "(prefers-reduced-motion: reduce)";

export function useReducedMotion(): boolean {
  return useSyncExternalStore(
    (changed) => {
      const query = matchMedia(MOTION);
      query.addEventListener("change", changed);
      return () => query.removeEventListener("change", changed);
    },
    () => matchMedia(MOTION).matches,
    () => false,
  );
}

/** The last part of the address, or null on the server and for addresses without one. */
export function useLastPart(): string | null {
  return useSyncExternalStore(
    () => () => undefined,
    () => location.pathname.split("/").filter(Boolean)[1] ?? "",
    () => null,
  );
}
