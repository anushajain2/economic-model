/** Everything the pages share: the scenario, its results, and the panel that explains them. */

import { create } from "zustand";
import { record } from "./analytics";
import { Engine, EngineError, smallDevice, type Finished } from "./engine";
import { readNpz } from "./npz";
import { fromToken, presetOf, settings, toToken } from "./scenario";
import { Graph, RunValues, type Step } from "./trace";
import type { GraphFile, Preset, Result, Scenario, Site } from "./types";

const PAUSE_MS = 300; // after the last change of a control, before a run starts

const OWN = { scenario: "custom", label: "Your scenario" };

export interface Run {
  scenario: Scenario;
  preset: string | null;
  result: Result;
  values: RunValues;
}

export type EngineState = "off" | "loading" | "ready" | "failed" | "outdated";

interface State {
  site: Site | null;
  graph: Graph | null;
  scenario: Scenario | null;
  run: Run | null;
  /** The first of two runs to compare; the other is whatever is on screen. */
  pinned: Run | null;
  engine: EngineState;
  /** Whether custom runs use fewer households than usual. */
  small: boolean;
  /** Share of the uncertainty runs done, or null when nothing is running. */
  progress: number | null;
  problem: string | null;
  quarter: number;
  /** The numbers opened one after the other; the last is on screen. */
  trail: Step[];

  load(site?: Site): Promise<Site>;
  show(preset: string): Promise<void>;
  open(token: string): Promise<boolean>;
  set(change: (scenario: Scenario) => Scenario): void;
  prepare(): void;
  /** The engine once it can answer, for questions about one job or household. */
  whenReady(): Promise<Engine>;
  valuesOf(found: Finished): RunValues;
  pin(run: Run | null): void;
  seek(quarter: number): void;
  trace(step: Step): void;
  deeper(step: Step): void;
  back(place: number): void;
  close(): void;
}

let loading: Promise<Site> | null = null;
let engine: Engine | null = null;
let timer: ReturnType<typeof setTimeout> | undefined;
let current: AbortController | null = null;

export async function getJson<T>(path: string, build?: string): Promise<T> {
  const answer = await fetch(`/data/${path}${build ? `?v=${build}` : ""}`);
  if (!answer.ok) throw new Error(`${path} can't be loaded (${answer.status})`);
  return (await answer.json()) as T;
}

export const useRipple = create<State>()((set, get) => {
  const valuesOf = (found: Finished) => {
    const { graph, site } = get();
    return new RunValues(readNpz(found.values), graph!, site!.keys);
  };

  const build = (found: Finished, preset: string | null): Run => ({
    scenario: found.result.scenario,
    preset,
    result: found.result,
    values: valuesOf(found),
  });

  const place = (run: Run, seek = false) =>
    set((state) => ({
      run,
      quarter: seek || !state.run ? run.values.quarters - 1 : state.quarter,
    }));

  const start = (small: boolean) => {
    const made = (engine = new Engine(get().site!, small));
    set({ engine: "loading", small });
    made.ready.then(
      () => {
        set({ engine: "ready" });
        const { scenario, run } = get();
        if (scenario && (!run || settings(scenario) !== settings(run.scenario))) void calculate(scenario);
      },
      (error: EngineError) => {
        made.stop();
        if (error.code === "version") set({ engine: "outdated" });
        // A device that can't hold everything may manage with fewer households.
        else if (!small) start(true);
        else set({ engine: "failed", progress: null, problem: error.message });
      },
    );
  };

  const calculate = async (scenario: Scenario) => {
    current?.abort();
    const mine = (current = new AbortController());
    if (!engine || get().engine !== "ready") return;
    set({ progress: 0, problem: null });
    try {
      const found = await engine.run(
        scenario,
        mine.signal,
        (first) => place(build(first, null)),
        (progress) => !mine.signal.aborted && set({ progress }),
      );
      if (mine.signal.aborted) return;
      place(build(found, null));
      record("run_completed");
    } catch (error) {
      if (mine.signal.aborted) return;
      set({ problem: error instanceof Error ? error.message : String(error) });
    }
    if (!mine.signal.aborted) set({ progress: null });
  };

  return {
    site: null,
    graph: null,
    scenario: null,
    run: null,
    pinned: null,
    engine: "off",
    small: false,
    progress: null,
    problem: null,
    quarter: 0,
    trail: [],

    load(given) {
      loading ??= (async () => {
        const site = given ?? (await getJson<Site>("site.json"));
        const graph = new Graph(await getJson<GraphFile>("graph.json", site.build));
        set({ site, graph });
        return site;
      })().catch((error: unknown) => {
        loading = null;
        throw error;
      });
      return loading;
    },

    async show(name) {
      const site = await get().load();
      const preset = site.presets.find((one) => one.name === name);
      if (!preset) return;
      clearTimeout(timer);
      current?.abort();
      set({ scenario: preset.scenario, progress: null, problem: null });
      const found = await precomputed(site, preset);
      if (get().scenario === preset.scenario) place(build(found, name), true);
      record("preset_view");
    },

    async open(token) {
      const site = await get().load();
      const scenario = fromToken(token);
      if (!scenario) return false;
      const preset = presetOf(scenario, site.presets);
      if (preset) await get().show(preset.name);
      else {
        const { versions } = site;
        // An old link is run on today's data: the old data may no longer be on the site.
        const uncertainty = { ...scenario.uncertainty, runs: site.runs };
        // Strangers write links, so the name in one isn't shown.
        set({ scenario: { ...scenario, ...OWN, version: versions, uncertainty } });
        get().prepare();
        if (get().engine === "ready") void calculate(get().scenario!);
      }
      return true;
    },

    set(change) {
      const { scenario, site } = get();
      if (!scenario || !site) return;
      const changed = change(scenario);
      const preset = presetOf(changed, site.presets);
      clearTimeout(timer);
      current?.abort();
      if (preset) {
        void get().show(preset.name);
        return;
      }
      const next: Scenario = {
        ...changed,
        ...OWN,
        uncertainty: { ...changed.uncertainty, runs: site.runs },
      };
      set({ scenario: next, problem: null, progress: null });
      record("control_changed");
      get().prepare();
      timer = setTimeout(() => void calculate(next), PAUSE_MS);
    },

    prepare() {
      if (engine || typeof Worker === "undefined") return;
      void get()
        .load()
        .then(() => engine ?? start(smallDevice()));
    },

    whenReady() {
      get().prepare();
      return new Promise((resolve, reject) => {
        const check = ({ engine: state }: State) => {
          if (state === "ready") resolve(engine!);
          else if (state === "failed" || state === "outdated") reject(new Error("The simulator can't start in this browser."));
          else return false;
          return true;
        };
        if (check(get())) return;
        const stop = useRipple.subscribe((state) => check(state) && stop());
      });
    },

    valuesOf,
    pin: (pinned) => set({ pinned }),
    seek: (quarter) => set({ quarter }),
    trace: (step) => {
      set({ trail: [step] });
      const { graph } = get();
      record("trace_opened", { leaf: graph?.find(step.id).node.leaf?.kind ?? "none" });
    },
    deeper: (step) => {
      set((state) => ({ trail: [...state.trail, step] }));
      const kind = get().graph?.find(step.id).node.leaf?.kind;
      if (kind) record("trace_opened", { leaf: kind });
    },
    back: (place) => set((state) => ({ trail: state.trail.slice(0, place + 1) })),
    close: () => set({ trail: [] }),
  };
});

async function precomputed(site: Site, { name }: Preset): Promise<Finished> {
  const [result, values] = await Promise.all([
    getJson<Result>(`presets/${name}/result.json`, site.build),
    fetch(`/data/presets/${name}/values.npz?v=${site.build}`).then((answer) => answer.arrayBuffer()),
  ]);
  return { result, values: new Uint8Array(values) };
}

export const linkTo = (scenario: Scenario) => `/s/${toToken(scenario)}`;
