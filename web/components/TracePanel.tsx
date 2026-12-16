"use client";

/** How did we get this? A chain of reasons, from a result down to its sources. */

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { Bars } from "./charts";
import { Formula } from "./Formula";
import { Markdown } from "./Markdown";
import { InsidePanel, Num } from "./Num";
import { narrate } from "@/lib/api";
import { quarterLabel } from "@/lib/format";
import { changedInputs, fromTemplate, pieces, subgraph } from "@/lib/narration";
import { getJson, useRipple, type Run } from "@/lib/store";
import type { Step } from "@/lib/trace";
import type { RegistryEntry, Site } from "@/lib/types";
import { BASIS } from "@/lib/words";

const MOST_MEMBERS = 8;

export function TracePanel() {
  const { trail, close, back, site, run, graph, load } = useRipple();
  const box = useRef<HTMLDialogElement>(null);
  const open = trail.length > 0;
  useEffect(() => {
    if (open) void load();
    if (open && !box.current?.open) box.current?.showModal();
    if (!open && box.current?.open) box.current.close();
  }, [open, load]);
  useEffect(() => {
    if (box.current) box.current.scrollTop = 0;
  }, [trail]);
  const step = trail.at(-1);
  return (
    <dialog
      ref={box}
      className="panel"
      aria-label="How this was worked out"
      onClose={close}
      onClick={(event) => event.target === box.current && close()}
    >
      {step && (
        <InsidePanel.Provider value={true}>
          <div className="flex items-start justify-between gap-3">
            <nav aria-label="Numbers you came through" className="text-sm">
              <ol className="flex flex-wrap gap-x-1">
                {trail.slice(0, -1).map((one, place) => (
                  <li key={place}>
                    <button type="button" className="link text-left" onClick={() => back(place)}>
                      {run && graph?.has(one.id) ? run.values.label(one.id) : "Back"}
                    </button>
                    <span aria-hidden> ›</span>
                  </li>
                ))}
              </ol>
            </nav>
            <button type="button" className="button shrink-0" onClick={close}>Close</button>
          </div>
          {site && run && graph ? <Level key={`${step.id}@${step.quarter}`} step={step} run={run} site={site} /> : <p className="mt-4">Loading…</p>}
        </InsidePanel.Provider>
      )}
    </dialog>
  );
}

function Level({ step, run, site }: { step: Step; run: Run; site: Site }) {
  const { values } = run;
  const { node, family, code } = values.graph.find(step.id);
  const every = code === "*";
  const when = quarterLabel(run.scenario.start, step.quarter);
  return (
    <div className="mt-4 space-y-5" data-node={step.id} data-kind={node.kind}>
      <header>
        <h2>{values.label(step.id)}</h2>
        {node.kind === "computed" && <p className="text-sm text-ink-2">{when}</p>}
      </header>
      {step.note && step.value !== undefined && (
        <p className="rounded-lg bg-accent-soft p-3 text-sm">
          You opened <Num id={step.id} value={step.value} view="scenario" quarter={step.quarter} note={step.note} /> {step.note}. Below is the same number for the whole country.
        </p>
      )}
      {node.kind === "computed" ? (
        every ? <Members family={family} quarter={step.quarter} run={run} /> : <Computed step={step} run={run} />
      ) : (
        <Leaf step={step} site={site} run={run} />
      )}
      {!every && node.kind === "computed" && (
        <>
          <section>
            <h3>How it&apos;s worked out</h3>
            <p className="mt-1 text-sm">{node.formula_words}.</p>
            {node.formula_tex && <Formula tex={node.formula_tex} />}
          </section>
          <Inputs step={step} run={run} />
          <Behind step={step} run={run} />
          <Explanation step={step} run={run} />
        </>
      )}
    </div>
  );
}

function Computed({ step: { id, quarter }, run }: { step: Step; run: Run }) {
  const range = run.values.range(id, quarter);
  const tile = run.result.tiles.find((one) => one.id === id && one.quarter === quarter && one.view === "diff");
  const ends = tile && tile.low !== null && tile.high !== null ? [tile.low, tile.high] : range;
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
      <dt className="text-ink-2">Without the changes</dt>
      <dd><Num id={id} view="baseline" quarter={quarter} per /></dd>
      <dt className="text-ink-2">With them</dt>
      <dd><Num id={id} view="scenario" quarter={quarter} per /></dd>
      <dt className="text-ink-2">Difference</dt>
      <dd className="font-semibold"><Num id={id} quarter={quarter} /></dd>
      {ends && (
        <>
          <dt className="text-ink-2">Likely range</dt>
          <dd>
            <Num id={id} quarter={quarter} value={ends[0]!} figures={2} /> to{" "}
            <Num id={id} quarter={quarter} value={ends[1]!} figures={2} />
          </dd>
        </>
      )}
    </dl>
  );
}

/** One number for each industry, occupation and so on, biggest change first. */
function Members({ family, quarter, run }: { family: string; quarter: number; run: Run }) {
  const [all, setAll] = useState(false);
  const ids = useMemo(() => {
    const size = (id: string) => Math.abs(run.values.value(id, "diff", quarter) ?? 0);
    return run.values.members(family).sort((a, b) => size(b) - size(a));
  }, [family, quarter, run]);
  return (
    <div>
      <p className="text-sm text-ink-2">One number for each. The biggest changes come first.</p>
      <table className="data-table mt-2">
        <thead>
          <tr><th scope="col">Name</th><th scope="col" className="right">With the changes</th><th scope="col" className="right">Difference</th></tr>
        </thead>
        <tbody>
          {(all ? ids : ids.slice(0, MOST_MEMBERS)).map((id) => (
            <tr key={id}>
              <th scope="row">{run.values.name(id)}</th>
              <td className="right"><Num id={id} view="scenario" quarter={quarter} /></td>
              <td className="right"><Num id={id} quarter={quarter} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      {!all && ids.length > MOST_MEMBERS && (
        <button type="button" className="link mt-2 text-sm" onClick={() => setAll(true)}>Show all</button>
      )}
    </div>
  );
}

function Inputs({ step, run }: { step: Step; run: Run }) {
  const deeper = useRipple((state) => state.deeper);
  const steps = run.values.graph.inputs(step.id, step.quarter);
  const moved = new Set(changedInputs(run.values, step.id, step.quarter).map((one) => one.id));
  return (
    <section>
      <h3>What goes into it</h3>
      <ul className="mt-1 divide-y divide-line text-sm">
        {steps.map((one) => {
          const { node, code } = run.values.graph.find(one.id);
          return (
            <li key={`${one.id}@${one.quarter}`} className="flex justify-between gap-3 py-2">
              <button type="button" className="link text-left" data-input={one.id} onClick={() => deeper(one)}>
                {run.values.label(one.id)}
                {one.quarter < step.quarter && <span className="text-ink-2"> (the quarter before)</span>}
              </button>
              {node.kind === "computed" && code !== "*" && moved.has(one.id) && (
                <span className="shrink-0"><Num id={one.id} quarter={one.quarter} /></span>
              )}
              {node.kind !== "computed" && <span className="shrink-0 text-ink-2">{SOURCE_NAMES[node.kind]}</span>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

const SOURCE_NAMES = { data: "Source", trial: "Trial", reasoning: "Reasoning", assumption: "Assumption" };

/** What caused a headline, and which assumptions move it most. */
function Behind({ step, run }: { step: Step; run: Run }) {
  const { result } = run;
  const tile = result.tiles.find((one) => one.id === step.id && one.quarter === step.quarter);
  if (!tile) return null;
  const causes = Object.entries(result.causes?.[tile.name] ?? {}).sort(([, a], [, b]) => Math.abs(b) - Math.abs(a));
  const top = result.drivers?.[tile.name]?.top ?? [];
  const most = Math.max(...top.map((one) => Math.abs(one.effect)), Number.MIN_VALUE);
  const noise = result.noise?.[tile.name];
  return (
    <>
      {causes.length > 0 && (
        <section>
          <h3>What caused the difference</h3>
          <div className="mt-2">
            <Bars signed unit={tile.unit} bars={causes.map(([name, value]) => ({ id: tile.id, label: result.cause_labels[name] ?? name, value }))} />
          </div>
          <p className="mt-2 text-sm text-ink-2">
            {run.preset
              ? "Effects overlap, so each one is averaged over every order in which they can be switched on."
              : "Effects overlap. For your own scenario they are switched on in one fixed order, so overlaps go to whichever comes first."}
          </p>
        </section>
      )}
      {top.length > 0 && (
        <section>
          <h3>What moves this most</h3>
          <p className="mt-1 text-sm text-ink-2">The uncertain inputs that matter most to this number. A longer bar matters more.</p>
          <ul className="mt-2 space-y-2 text-sm">
            {top.map((one) => (
              <li key={one.id}>
                {one.label} <span className="text-ink-2">({one.effect < 0 ? "more of it lowers the number" : "more of it raises the number"})</span>
                <div aria-hidden className="mt-1 h-2 rounded-r" style={{ width: `${(Math.abs(one.effect) / most) * 100}%`, background: "var(--series-1)" }} />
              </li>
            ))}
          </ul>
        </section>
      )}
      {noise != null && (
        <p className="text-sm text-ink-2">
          Who loses a job is partly a draw of lots. Luck alone moves this number by about{" "}
          <Num id={tile.id} quarter={tile.quarter} value={noise} unit="fraction" change={false} figures={1} /> of its likely range.
        </p>
      )}
    </>
  );
}

function Explanation({ step, run }: { step: Step; run: Run }) {
  const found = useMemo(() => {
    const tile = run.result.tiles.find((one) => one.id === step.id);
    const top = tile ? (run.result.drivers?.[tile.name]?.top ?? []) : [];
    return subgraph(run.values, step.id, step.quarter, top.map((one) => `parameter.${one.id}`));
  }, [step, run]);
  const [text, setText] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const write = async () => {
    setBusy(true);
    setText((await narrate(found)) ?? fromTemplate(found));
    setBusy(false);
  };
  return (
    <section aria-live="polite">
      {text === null ? (
        <button type="button" className="button" disabled={busy} onClick={() => void write()}>
          {busy ? "Writing…" : "Explain in plain English"}
        </button>
      ) : (
        <>
          <h3>In plain English</h3>
          <p className="mt-1 text-sm">
            {pieces(text, found).map((part, place) =>
              typeof part === "string" ? part : <Num key={place} id={part.id} quarter={part.quarter} value={part.value} change unsigned />,
            )}
          </p>
        </>
      )}
    </section>
  );
}

// --- where chains end ---

function Leaf({ step, site, run }: { step: Step; site: Site; run: Run }) {
  const { node } = run.values.graph.find(step.id);
  if (step.id.startsWith("parameter.")) {
    const entry = site.registry.find((one) => `parameter.${one.id}` === step.id);
    if (entry) return <AssumptionCard entry={entry} build={site.build} id={step.id} />;
  }
  if (step.id === "data.exposure.activity_saving" || node.kind === "trial") return <TrialEvidenceCard />;
  if (node.kind === "data") return <DataSourceCard id={step.id} site={site} />;
  if (step.id.startsWith("scenario.")) {
    return <p className="text-sm">This is one of the scenario&apos;s settings. Change it, and everything that depends on it is worked out again.</p>;
  }
  return (
    <section data-leaf="assumption">
      <p className="text-sm">{node.formula_words}.</p>
      <p className="mt-2 text-sm text-ink-2">This is a simplification built into the model, not a measurement.</p>
    </section>
  );
}

function DataSourceCard({ id, site }: { id: string; site: Site }) {
  const entry = site.arrays[id.replace(/^data\./, "")];
  const sources = site.sources.filter((one) => entry?.sources.includes(one.id));
  return (
    <section data-leaf="data" className="space-y-2 text-sm">
      <p>This comes straight from source data, the same in every scenario.</p>
      <ul className="space-y-2">
        {sources.map((one) => (
          <li key={one.id} className="rounded-lg border border-line p-3">
            <p className="font-semibold">{one.title}</p>
            <p className="text-ink-2">Release: {one.release}</p>
          </li>
        ))}
      </ul>
      {entry?.placeholder && <p className="rounded-lg border border-notice-line bg-notice p-3">This number is made up. Real data will replace it.</p>}
    </section>
  );
}

function TrialEvidenceCard() {
  return (
    <section data-leaf="trial" className="space-y-2 text-sm">
      <p>How much time AI saves is measured by giving AI systems real work samples, grading what they produce, and counting the time to check and fix it.</p>
      <p><Link className="link" href="/trials">See every activity and its trials</Link></p>
    </section>
  );
}

function AssumptionCard({ entry, build, id }: { entry: RegistryEntry; build: string; id: string }) {
  const [notes, setNotes] = useState<Record<string, string> | null>(null);
  const reasoned = entry.basis === "reasoning";
  useEffect(() => {
    if (reasoned) void getJson<Record<string, string>>("reasoning.json", build).then(setNotes);
  }, [reasoned, build]);
  return (
    <section data-leaf={entry.placeholder ? "assumption" : reasoned ? "reasoning" : "data"} className="space-y-3">
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
        <dt className="text-ink-2">Value used</dt>
        <dd><Num id={id} value={entry.value} unit={null} view="scenario" /></dd>
        {entry.range && (
          <>
            <dt className="text-ink-2">Could be</dt>
            <dd><Num id={id} value={entry.range[0]} unit={null} view="scenario" /> to <Num id={id} value={entry.range[1]} unit={null} view="scenario" /></dd>
          </>
        )}
        <dt className="text-ink-2">Rests on</dt>
        <dd>{BASIS[entry.basis]}</dd>
      </dl>
      {entry.placeholder && <p className="rounded-lg border border-notice-line bg-notice p-3 text-sm">This value is a stand-in until it can be measured.</p>}
      {reasoned ? notes && <Markdown text={notes[entry.reference] ?? ""} /> : <p className="text-sm">{entry.reference}</p>}
    </section>
  );
}
