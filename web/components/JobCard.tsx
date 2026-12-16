"use client";

import Fuse from "fuse.js";
import { useEffect, useMemo, useState } from "react";
import { Num } from "./Num";
import { ScenarioPicker } from "./ScenarioPicker";
import { MadeUp } from "./Shell";
import { record } from "@/lib/analytics";
import { liveFeatures, matchTitle } from "@/lib/api";
import { hasPolicies } from "@/lib/controls";
import { format, quarterLabel } from "@/lib/format";
import { draw, share } from "@/lib/image";
import { useOpened } from "@/lib/opened";
import { NO_POLICY } from "@/lib/scenario";
import { getJson, useRipple, type Run } from "@/lib/store";
import type { Job, JobTask } from "@/lib/types";
import { STATUS } from "@/lib/words";

const MOST_MATCHES = 6;
const MOST_LETTERS = 100;
const ROUGH = 0.4; // how different a title may be and still be offered

export function JobCard() {
  useOpened();
  const { site, run } = useRipple();
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [chosen, setChosen] = useState<Job | null>(null);
  useEffect(() => {
    if (site) getJson<Job[]>("jobs.json", site.build).then(setJobs, () => setFailed(true));
  }, [site]);
  return (
    <>
      <MadeUp />
      <h1>What AI could do in your job</h1>
      <p className="mt-3 max-w-2xl text-ink-2">Everything here is about an occupation as a whole. It can&apos;t say what happens to any one person.</p>
      <div className="mt-6 space-y-4">
        {failed && <p className="card">The list of occupations can&apos;t be loaded. Check your connection and reload.</p>}
        {jobs && !chosen && <Search jobs={jobs} choose={(job) => { record("job_card_used"); setChosen(job); }} />}
        {jobs && chosen && run && <Card job={chosen} jobs={jobs} run={run} again={() => setChosen(null)} />}
      </div>
    </>
  );
}

function Search({ jobs, choose }: { jobs: Job[]; choose: (job: Job) => void }) {
  const [title, setTitle] = useState("");
  const [picked, setPicked] = useState<Job | null>(null);
  const [more, setMore] = useState<Job[]>([]);
  const fuse = useMemo(() => new Fuse(jobs, { keys: ["label", "titles"], threshold: ROUGH, ignoreLocation: true, includeMatches: true }), [jobs]);
  const close = fuse.search(title.trim(), { limit: MOST_MATCHES });
  const found = [...new Set([...more, ...close.map(({ item }) => item)])];
  // The everyday title that matched, where the official name alone wouldn't explain it.
  const also = new Map(close.map(({ item, matches }) => [item, matches?.some(({ key }) => key === "label") ? undefined : matches?.[0]?.value]));
  return (
    <section className="card space-y-3">
      <label className="block font-semibold" htmlFor="title">Your job title</label>
      <input id="title" className="field" maxLength={MOST_LETTERS} autoComplete="organization-title" value={title} onChange={(event) => { setTitle(event.target.value); setPicked(null); setMore([]); }} />
      {title.trim() && (
        <fieldset>
          <legend className="text-sm">{found.length ? "Which official occupation is closest?" : "No occupation matches. Try a more general title."}</legend>
          <div className="mt-2 space-y-1">
            {found.map((job) => (
              <label key={job.code} className="flex min-h-11 cursor-pointer items-center gap-3 rounded-lg px-2 has-checked:bg-accent-soft">
                <input type="radio" name="occupation" className="accent-[var(--accent)]" checked={picked === job} onChange={() => setPicked(job)} />
                <span>{job.label}{also.get(job) && <span className="block text-sm text-ink-2">Also called {also.get(job)}</span>}</span>
              </label>
            ))}
          </div>
          {liveFeatures && (
            <button type="button" className="link mt-2 text-sm" onClick={() => void matchTitle(title).then((codes) => setMore(jobs.filter((job) => codes.includes(job.code))))}>None of these? Look more widely</button>
          )}
        </fieldset>
      )}
      <button type="button" className="button button-main" disabled={!picked} onClick={() => picked && choose(picked)}>Yes, show this occupation</button>
    </section>
  );
}

function Card({ job, jobs, run, again }: { job: Job; jobs: Job[]; run: Run; again: () => void }) {
  const id = `employment.occupation.${job.code}`;
  const exposure = `exposure.occupation.${job.code}`;
  const last = run.values.quarters - 1;
  const range = run.values.range(id, last);
  const [low, middle, high] = job.saving;
  const base = run.values.value(id, "baseline", last) ?? 0;
  const change = run.values.value(id, "diff", last) ?? 0;
  const peak = quarterLabel(run.scenario.start, Math.min(last, Math.round(run.scenario.ai.years_to_peak * 4) - 1));
  const picture = () => {
    record("share_image");
    void draw({
      title: job.label,
      rows: [
        { label: "Working time AI could save", value: format(middle, "fraction"), range: `Likely ${format(low, "fraction", { figures: 2 })} to ${format(high, "fraction", { figures: 2 })}` },
        ...(base ? [{ label: "Change in jobs in this occupation", value: format(change / base, "fraction").replace(/^(?=\d)/, "+") }] : []),
      ],
      settings: job.moves.length ? [`Most common next jobs: ${job.moves.map((one) => name(one.to)).join(", ")}`] : [],
      note: `${run.result.placeholder ? "Made-up example economy. " : ""}A simulation of assumptions, not a forecast.`,
    }).then((made) => share(made, "ripple-job"));
  };
  const name = (code: string) => jobs.find((one) => one.code === code)?.label ?? code;
  return (
    <article className="space-y-4" data-job={job.code}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <h2 className="text-2xl!">{job.label}</h2>
        <button type="button" className="button" onClick={again}>Another job</button>
      </div>
      <section className="card">
        <h3 className="text-ink-2">Working time today&apos;s AI could save</h3>
        <p className="text-2xl font-semibold"><Num id={exposure} value={middle} unit="fraction" view="scenario" /></p>
        <p className="text-sm">Likely <Num id={exposure} value={low} unit="fraction" view="scenario" figures={2} /> to <Num id={exposure} value={high} unit="fraction" view="scenario" figures={2} /></p>
        <p className="mt-1 text-sm text-ink-2">After the time needed to check and fix what AI makes. Robots aren&apos;t counted.</p>
      </section>
      <div className="grid gap-4 md:grid-cols-2">
        <Tasks title="Where AI helps most" tasks={job.helped} exposure={exposure} empty="No task in this occupation is helped by today's AI." />
        <Tasks title="Where it helps least" tasks={job.untouched} exposure={exposure} empty="Every task in this occupation is helped to some degree." />
      </div>
      <section className="card space-y-3">
        <h3>Jobs in this occupation</h3>
        <ScenarioPicker />
        <p>
          <span className="text-2xl font-semibold"><Num id={id} quarter={last} /></span> by {quarterLabel(run.scenario.start, last)}, out of <Num id={id} view="baseline" quarter={last} /> without the changes.
        </p>
        {range && <p className="text-sm">Likely <Num id={id} quarter={last} value={range[0]} figures={2} /> to <Num id={id} quarter={last} value={range[1]} figures={2} /></p>}
        <p className="text-sm text-ink-2">In this scenario, AI use at companies reaches its highest around {peak}.</p>
        <WithoutPolicies key={run.result.hash} id={id} quarter={last} run={run} />
      </section>
      <section className="card">
        <h3>Where people in this occupation most often move</h3>
        {job.moves.length ? (
          <div className="mt-2 overflow-x-auto" tabIndex={0} role="region" aria-label="Next occupations, as a table">
            <table className="data-table">
              <thead><tr><th scope="col">Occupation</th><th scope="col" className="right">Share of moves</th><th scope="col" className="right">Typical pay</th><th scope="col" className="right">Time AI could save there</th></tr></thead>
              <tbody>
                {job.moves.map((one) => (
                  <tr key={one.to}>
                    <th scope="row">{name(one.to)}</th>
                    <td className="right"><Num id="data.transitions.transitions" value={one.share} unit="fraction" view="scenario" /></td>
                    <td className="right"><Num id="data.labour.wage" value={one.pay} unit="index, base year = 1" change /></td>
                    <td className="right"><Num id={`exposure.occupation.${one.to}`} value={jobs.find((other) => other.code === one.to)?.saving[1] ?? 0} unit="fraction" view="scenario" /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="mt-2 text-sm">The data shows no moves out of this occupation.</p>}
      </section>
      <button type="button" className="button" onClick={picture}>Make an image to share</button>
    </article>
  );
}

function Tasks({ title, tasks, exposure, empty }: { title: string; tasks: JobTask[]; exposure: string; empty: string }) {
  return (
    <section className="card">
      <h3>{title}</h3>
      {tasks.length === 0 && <p className="mt-2 text-sm">{empty}</p>}
      <ul className="mt-2 divide-y divide-line text-sm">
        {tasks.map((one) => (
          <li key={one.label} className="py-2">
            {one.label}
            <span className="block text-ink-2">
              Time saved: <Num id={exposure} value={one.saving} unit="fraction" view="scenario" note="on this one task" />. {STATUS[one.status]}.
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** The same scenario without its policies, worked out only when asked for. */
function WithoutPolicies({ id, quarter, run }: { id: string; quarter: number; run: Run }) {
  const whenReady = useRipple((state) => state.whenReady);
  const valuesOf = useRipple((state) => state.valuesOf);
  const [state, setState] = useState<number | "off" | "busy" | "failed">("off");
  if (!hasPolicies(run.scenario)) return <p className="text-sm text-ink-2">This scenario has no policies. Add some to see whether they change the picture.</p>;
  const work = async () => {
    setState("busy");
    try {
      const engine = await whenReady();
      const found = valuesOf(await engine.central({ ...run.scenario, policy: NO_POLICY }));
      setState(found.value(id, "diff", quarter) ?? 0);
    } catch {
      setState("failed");
    }
  };
  if (typeof state === "number") return <p className="text-sm" data-without-policies>Without the policies: <Num id={id} quarter={quarter} value={state} note="in the same scenario without its policies" />.</p>;
  if (state === "failed") return <p className="text-sm">This can&apos;t be worked out in this browser.</p>;
  return <button type="button" className="button" disabled={state === "busy"} onClick={() => void work()}>{state === "busy" ? "Working it out…" : "Compare without the policies"}</button>;
}
