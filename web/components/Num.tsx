"use client";

/** Every number on the site. It opens the panel that shows how the number was worked out. */

import { createContext, useContext } from "react";
import { format, period, type Style } from "@/lib/format";
import { useRipple } from "@/lib/store";
import type { View } from "@/lib/types";

/** Whether a number is already inside the panel, so that opening it goes one level deeper. */
export const InsidePanel = createContext(false);

interface Props extends Style {
  id: string;
  quarter?: number;
  view?: View;
  /** Given for numbers that aren't in the run on screen, such as another run's. */
  value?: number;
  unit?: string | null;
  /** What a given value is for, if it isn't the whole country: "for households like these". */
  note?: string;
  /** Also say "a quarter" after money and hours. */
  per?: boolean;
  className?: string;
}

export function Num(props: Props) {
  const { id, view = "diff", value, unit, note, per, className = "", change, ...style } = props;
  const inside = useContext(InsidePanel);
  const { run, graph, trace, deeper } = useRipple();
  const now = useRipple((state) => state.quarter);
  const quarter = props.quarter ?? now;
  const found = value ?? run?.values.value(id, view, quarter) ?? null;
  const measured = unit === undefined ? (graph?.find(id).node.unit ?? null) : unit;
  if (found === null) return <span className={className}>–</span>;
  const text = format(found, measured, { ...style, change: change ?? view === "diff" });
  const time = per ? period(measured) : "";
  return (
    <>
      <button
        type="button"
        data-num={id}
        className={`num ${className}`}
        onClick={() =>
          (inside ? deeper : trace)({ id, quarter, ...(note ? { note, value: found } : {}) })
        }
      >
        {text}
        <span className="sr-only">, show how this was worked out</span>
      </button>
      {time && <span className="text-ink-2"> {time}</span>}
    </>
  );
}
