"use client";

/**
 * How the effects spread: which industries AI saves money in, what companies do with it, where
 * it lands, and what changes after that. Widths are dollars, on one scale for all quarters.
 */

import { sankey, sankeyLinkHorizontal } from "d3-sankey";
import { useMemo, useRef } from "react";
import { Frame } from "./charts";
import { Num } from "./Num";
import { flowsOf, OTHERS, spread, USES_OF_SAVINGS, type Flow } from "@/lib/flows";
import { useWidth } from "@/lib/hooks";
import { useRipple, type Run } from "@/lib/store";

interface Place {
  id: string;
}
interface Band {
  source: string;
  target: string;
  value: number;
  flow: Flow;
}

const HEIGHT = 380;
const ROOM = { narrow: 40, wide: 58 }; // for one label
const NODE = 10;
const NARROW = 560;

export function RippleMap({ run }: { run: Run }) {
  const quarter = useRipple((state) => state.quarter);
  const { industries, flows } = useMemo(() => flowsOf(run), [run]);
  const name = (code: string) => (code === OTHERS ? "All other industries" : run.values.name(`savings.industry.${code}`));
  const uses = USES_OF_SAVINGS.filter((use) => flows.some((flow) => flow.use === use));
  if (!flows.length) {
    return (
      <section className="card">
        <h3>How it spreads</h3>
        <p className="mt-1 text-sm text-ink-2">In this scenario AI saves companies nothing, so there is nothing to follow.</p>
      </section>
    );
  }
  const largest = [...uses].sort((a, b) => run.values.value(b.total, "diff", quarter)! - run.values.value(a.total, "diff", quarter)!)[0]!;
  return (
    <div className="space-y-3">
      <Frame
        title="How it spreads"
        summary={
          <>
            AI saves companies <Num id="savings.total" per change={false} />. The largest part: {largest.label.toLowerCase()}, <Num id={largest.total} per change={false} />.
          </>
        }
        table={<FlowTable run={run} industries={industries} name={name} />}
        note="Left: where AI saves money. Right: what companies do with it. Wider bands are more dollars, and the bars show the most that each one reaches."
      >
        <Drawing flows={flows} industries={industries} uses={uses} name={name} quarter={quarter} />
      </Frame>
      <SecondRound run={run} />
    </div>
  );
}

function Drawing({ flows, industries, uses, name, quarter }: { flows: Flow[]; industries: string[]; uses: typeof USES_OF_SAVINGS; name: (code: string) => string; quarter: number }) {
  const place = useRef<HTMLDivElement>(null);
  const width = useWidth(place);
  const trace = useRipple((state) => state.trace);
  const narrow = width < NARROW;
  const side = narrow ? width * 0.36 : 210;
  const layout = useMemo(() => {
    if (!width) return null;
    const nodes: Place[] = [...industries.map((id) => ({ id: `from ${id}` })), ...uses.map((use) => ({ id: `to ${use.name}` }))];
    const links: Band[] = flows.map((flow) => ({ source: `from ${flow.industry}`, target: `to ${flow.use.name}`, value: flow.most, flow }));
    return sankey<Place, Band>()
      .nodeId((node) => node.id)
      .nodeWidth(NODE)
      .nodePadding(narrow ? 26 : 30)
      .nodeSort(null)
      .linkSort(null)
      .extent([[side, 8], [width - side, HEIGHT - 8]])({ nodes, links });
  }, [width, side, narrow, flows, industries, uses]);
  const labels = useMemo(() => {
    const places = new Map<string, number>();
    for (const left of [true, false]) {
      const nodes = (layout?.nodes ?? []).filter((node) => node.id.startsWith("from ") === left);
      const middles = nodes.map((node) => ((node.y0 ?? 0) + (node.y1 ?? 0)) / 2);
      spread(middles, narrow ? ROOM.narrow : ROOM.wide, HEIGHT).forEach((y, place) => places.set(nodes[place]!.id, y));
    }
    return places;
  }, [layout, narrow]);
  const path = sankeyLinkHorizontal<Place, Band>();
  return (
    <div ref={place} className="relative" style={{ height: HEIGHT }} data-chart="ripple-map">
      {layout && (
        <>
          <svg width={width} height={HEIGHT} aria-hidden>
            {layout.links.map((link) => {
              const share = link.flow.byQuarter[quarter]! / link.flow.most;
              const id = link.flow.industry === OTHERS ? link.flow.use.total : `${link.flow.use.family}.${link.flow.industry}`;
              return (
                <path
                  key={`${link.flow.industry} ${link.flow.use.name}`}
                  d={path(link) ?? ""}
                  className="flow cursor-pointer opacity-55 hover:opacity-90"
                  fill="none"
                  stroke={link.flow.use.color}
                  strokeWidth={Math.max(share * (link.width ?? 0), share > 0 ? 1 : 0)}
                  onClick={() => trace({ id, quarter })}
                >
                  <title>{`${name(link.flow.industry)}: ${link.flow.use.label.toLowerCase()}`}</title>
                </path>
              );
            })}
            {layout.nodes.map((node) => (
              <rect
                key={node.id}
                x={node.x0}
                y={node.y0}
                width={NODE}
                height={Math.max((node.y1 ?? 0) - (node.y0 ?? 0), 2)}
                rx={2}
                fill={uses.find((use) => `to ${use.name}` === node.id)?.color ?? "var(--axis)"}
              />
            ))}
          </svg>
          {layout.nodes.map((node) => {
            const use = uses.find((one) => `to ${one.name}` === node.id);
            const code = node.id.slice("from ".length);
            return (
              <div
                key={node.id}
                className={`absolute -translate-y-1/2 text-xs leading-tight sm:text-sm ${use ? "pl-2" : "pr-2 text-right"}`}
                style={{ top: labels.get(node.id), width: side, ...(use ? { right: 0 } : { left: 0 }) }}
              >
                {use ? (
                  <>
                    <span className="block font-semibold">{use.label}</span>
                    <Num id={use.total} quarter={quarter} change={false} />
                    {!narrow && <span className="block text-ink-2">{use.lands}</span>}
                  </>
                ) : (
                  <>
                    <span className="block font-semibold">{name(code)}</span>
                    {code !== OTHERS && <Num id={`savings.industry.${code}`} quarter={quarter} change={false} />}
                  </>
                )}
              </div>
            );
          })}
        </>
      )}
    </div>
  );
}

function FlowTable({ run, industries, name }: { run: Run; industries: string[]; name: (code: string) => string }) {
  return (
    <table className="data-table">
      <thead>
        <tr>
          <th scope="col">Industry</th>
          {USES_OF_SAVINGS.map((use) => <th key={use.name} scope="col" className="right">{use.label}</th>)}
        </tr>
      </thead>
      <tbody>
        {industries.filter((code) => code !== OTHERS).map((code) => (
          <tr key={code}>
            <th scope="row">{name(code)}</th>
            {USES_OF_SAVINGS.map((use) => <td key={use.name} className="right"><Num id={`${use.family}.${code}`} change={false} /></td>)}
          </tr>
        ))}
        <tr>
          <th scope="row">{run.values.members("savings.industry").length > industries.length ? "All industries" : "Total"}</th>
          {USES_OF_SAVINGS.map((use) => <td key={use.name} className="right"><Num id={use.total} change={false} /></td>)}
        </tr>
      </tbody>
    </table>
  );
}

/** What changes once people and companies react. */
function SecondRound({ run }: { run: Run }) {
  const quarter = useRipple((state) => state.quarter);
  const change = (id: string) => run.values.value(id, "diff", quarter) ?? 0;
  const jobs = run.values.members("employment.industry").sort((a, b) => change(a) - change(b));
  const most = jobs[0]!;
  const least = jobs.at(-1)!;
  return (
    <section className="card">
      <h3>And then</h3>
      <ul className="mt-2 grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
        <li>Household spending changes by <b><Num id="spending.total" per /></b>, as pay, prices and dividends move.</li>
        <li>Jobs change by <b><Num id="employment.total" /></b> in all, including those lost or won through spending.</li>
        <li>{change(most) < 0 ? "Jobs fall most in" : "Jobs rise least in"} {run.values.name(most).toLowerCase()}: <b><Num id={most} /></b>.</li>
        <li>{change(least) > 0 ? "They rise most in" : "They fall least in"} {run.values.name(least).toLowerCase()}: <b><Num id={least} /></b>.</li>
      </ul>
    </section>
  );
}
