"use client";

/** Standard charts. Each has a one-line summary, a legend where needed and a table of numbers. */

import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import type * as PlotModule from "@observablehq/plot";
import { Num } from "./Num";
import { axis } from "@/lib/format";
import { useWidth } from "@/lib/hooks";

export interface Line {
  id: string;
  label: string;
  values: number[];
  color: string;
}

interface FrameProps {
  title: string;
  summary: ReactNode;
  children: ReactNode;
  table: ReactNode;
  legend?: { label: string; color: string }[];
  note?: string;
}

export function Frame({ title, summary, children, table, legend, note }: FrameProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <section className="card" aria-labelledby={id}>
      <div className="flex items-start justify-between gap-3">
        <h3 id={id}>{title}</h3>
        <button type="button" className="link shrink-0 text-sm" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Show chart" : "Show table"}
        </button>
      </div>
      <p className="mt-1 text-sm text-ink-2">{summary}</p>
      {open ? (
        <div className="mt-3 max-h-96 overflow-auto" tabIndex={0} role="region" aria-label={`${title}, as a table`}>
          {table}
        </div>
      ) : (
        <>
          {legend && legend.length > 1 && (
            <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm text-ink-2">
              {legend.map((one) => (
                <li key={one.label} className="flex items-center gap-1.5">
                  <span aria-hidden className="inline-block h-0.5 w-4" style={{ background: one.color }} />
                  {one.label}
                </li>
              ))}
            </ul>
          )}
          <div className="mt-3">{children}</div>
        </>
      )}
      {note && <p className="mt-3 text-sm text-ink-2">{note}</p>}
    </section>
  );
}

type Draw = (plot: typeof PlotModule, width: number) => Element;

/** Draw with Observable Plot, again whenever the width or the data change. */
function Drawing({ draw, label }: { draw: Draw; label: string }) {
  const place = useRef<HTMLDivElement>(null);
  const width = useWidth(place);
  useEffect(() => {
    if (!width) return;
    let wanted = true;
    void import("@observablehq/plot").then((plot) => {
      if (wanted) place.current?.replaceChildren(draw(plot, width));
    });
    return () => {
      wanted = false;
    };
  }, [draw, width]);
  return <div ref={place} className="plot min-h-40" role="img" aria-label={label} />;
}

const STYLE = { background: "transparent", color: "var(--ink-2)", fontSize: "12px", overflow: "visible" };

interface LinesProps {
  title: string;
  summary: ReactNode;
  unit: string;
  lines: Line[];
  quarters: string[];
  /** Whether the lines are changes, written with a sign. */
  signed?: boolean;
  note?: string;
}

export function LineChart({ title, summary, unit, lines, quarters, signed = false, note }: LinesProps) {
  const rows = lines.flatMap((line) =>
    line.values.map((value, quarter) => ({ quarter, value, label: line.label, color: line.color })),
  );
  const draw: Draw = (Plot, width) =>
    Plot.plot({
      width,
      height: 240,
      marginLeft: 56,
      marginRight: 16,
      style: STYLE,
      x: {
        label: null,
        ticks: quarters.map((_, quarter) => quarter).filter((quarter) => quarter % (width < 420 ? 8 : 4) === 0),
        tickFormat: (quarter: number) => quarters[quarter] ?? "",
        tickSize: 0,
      },
      y: { label: null, ticks: 4, tickFormat: (value: number) => axis(value, unit), tickSize: 0 },
      color: { type: "identity" },
      marks: [
        Plot.gridY({ stroke: "var(--line)", strokeOpacity: 1, ticks: 4 }),
        Plot.ruleY([0], { stroke: "var(--axis)" }),
        Plot.lineY(rows, { x: "quarter", y: "value", stroke: "color", z: "label", strokeWidth: 2, strokeLinecap: "round", strokeLinejoin: "round" }),
        Plot.ruleX(rows, Plot.pointerX({ x: "quarter", stroke: "var(--axis)" })),
        Plot.dot(rows, Plot.pointerX({ x: "quarter", y: "value", r: 4, fill: "color", stroke: "var(--surface)", strokeWidth: 2 })),
        Plot.tip(
          quarters.map((_, quarter) => ({ quarter })),
          Plot.pointerX({
            x: "quarter",
            fill: "var(--surface)",
            stroke: "var(--axis)",
            title: ({ quarter }: { quarter: number }) =>
              [quarters[quarter], ...lines.map((line) => `${axis(line.values[quarter]!, unit)}  ${line.label}`)].join("\n"),
          }),
        ),
      ],
    });
  const table = (
    <table className="data-table">
      <thead>
        <tr>
          <th scope="col">Quarter</th>
          {lines.map((line) => <th key={line.label} scope="col" className="right">{line.label}</th>)}
        </tr>
      </thead>
      <tbody>
        {quarters.map((name, quarter) => (
          <tr key={name}>
            <th scope="row">{name}</th>
            {lines.map((line) => (
              <td key={line.label} className="right">
                <Num id={line.id} quarter={quarter} value={line.values[quarter]!} unit={unit} change={signed} />
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
  return (
    <Frame title={title} summary={summary} legend={lines} table={table} note={note}>
      <Drawing draw={draw} label={`${title}: a line chart. The table holds every number.`} />
    </Frame>
  );
}

export interface Bar {
  id: string;
  label: string;
  value: number;
  low?: number | null;
  high?: number | null;
}

interface BarsProps {
  title: string;
  summary: ReactNode;
  unit: string;
  bars: Bar[];
  /** What the bars are a change in gets two colours; a plain amount gets one. */
  signed?: boolean;
  note?: string;
}

export function BarChart({ title, summary, unit, bars, signed = false, note }: BarsProps) {
  return (
    <Frame title={title} summary={summary} note={note} table={<BarTable unit={unit} bars={bars} signed={signed} />}>
      <Bars unit={unit} bars={bars} signed={signed} />
    </Frame>
  );
}

/** Horizontal bars with a name and a number each, drawn in HTML so long names can wrap. */
export function Bars({ unit, bars, signed = false }: Pick<BarsProps, "unit" | "bars" | "signed">) {
  const ends = bars.flatMap((bar) => [bar.value, bar.low ?? 0, bar.high ?? 0]);
  const most = Math.max(0, ...ends);
  const least = Math.min(0, ...ends);
  const span = most - least || 1;
  const at = (value: number) => ((value - least) / span) * 100;
  return (
    <ul className="space-y-3">
      {bars.map((bar) => (
        <li key={bar.id} className="text-sm">
          <div className="flex justify-between gap-3">
            <span>{bar.label}</span>
            <Num id={bar.id} value={bar.value} unit={unit} change={signed} />
          </div>
          <div className="relative mt-1 h-3" aria-hidden>
            <div className="absolute inset-y-0 w-px" style={{ left: `${at(0)}%`, background: "var(--axis)" }} />
            <div
              className="absolute inset-y-0"
              style={{
                left: `${at(Math.min(0, bar.value))}%`,
                width: `${Math.abs(at(bar.value) - at(0))}%`,
                background: signed && bar.value < 0 ? "var(--down)" : "var(--up)",
                borderRadius: bar.value < 0 ? "4px 0 0 4px" : "0 4px 4px 0",
              }}
            />
            {bar.low != null && bar.high != null && (
              <div
                className="absolute top-1/2 h-0.5 -translate-y-1/2"
                style={{ left: `${at(bar.low)}%`, width: `${at(bar.high) - at(bar.low)}%`, background: "var(--ink)" }}
              />
            )}
          </div>
        </li>
      ))}
    </ul>
  );
}

function BarTable({ unit, bars, signed }: Pick<BarsProps, "unit" | "bars" | "signed">) {
  const ranged = bars.some((bar) => bar.low != null);
  return (
    <table className="data-table">
      <thead>
        <tr>
          <th scope="col">Name</th>
          <th scope="col" className="right">Middle value</th>
          {ranged && <th scope="col" className="right">Likely range</th>}
        </tr>
      </thead>
      <tbody>
        {bars.map((bar) => (
          <tr key={bar.id}>
            <th scope="row">{bar.label}</th>
            <td className="right"><Num id={bar.id} value={bar.value} unit={unit} change={signed} /></td>
            {ranged && bar.low != null && bar.high != null && (
              <td className="right">
                <Num id={bar.id} value={bar.low} unit={unit} change={signed} figures={2} /> to{" "}
                <Num id={bar.id} value={bar.high} unit={unit} change={signed} figures={2} />
              </td>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
