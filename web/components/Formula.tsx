"use client";

import { useEffect, useRef } from "react";
import "katex/dist/katex.min.css";

/** A formula in maths. The library is large, so it loads only when a formula is opened. */
export function Formula({ tex }: { tex: string }) {
  const place = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let wanted = true;
    void import("katex").then(({ default: katex }) => {
      if (wanted && place.current) katex.render(tex, place.current, { throwOnError: false, displayMode: true });
    });
    return () => {
      wanted = false;
    };
  }, [tex]);
  return <div ref={place} className="overflow-x-auto text-sm" />;
}
