/** A few workers that share the runs of one scenario. */

import type { FromWorker, Job, Setup, ToWorker } from "./protocol";
import type { HouseholdPath, Result, Scenario, Similar, Site } from "./types";

const MOST_WORKERS = 4;
const RUNS_AT_ONCE = 2; // small enough that a change of mind doesn't wait long
const FIRST_RANGE_PARTS = 8; // enough runs for a first, rougher range
const LOW_MEMORY_GB = 4;
export const FEWER_HOUSEHOLDS = 5_000;

export class EngineError extends Error {
  constructor(
    readonly code: "version" | "scenario" | "failed" | "cancelled",
    message: string,
  ) {
    super(message);
  }
}

interface Reply {
  text: string;
  buffers: ArrayBuffer[];
}

interface Waiting {
  resolve(reply: Reply): void;
  reject(error: EngineError): void;
}

class Member {
  readonly ready: Promise<void>;
  readonly waiting = new Map<string, Waiting>();
  private readonly worker: Worker;
  private count = 0;

  constructor(setup: Setup, place: number) {
    this.worker = new Worker(process.env.NEXT_PUBLIC_WORKER!, {
      type: "module",
      name: `engine ${place}`,
    });
    this.ready = new Promise((resolve, reject) => {
      const fail = (error: EngineError) => {
        reject(error);
        this.waiting.forEach((one) => one.reject(error));
        this.waiting.clear();
      };
      this.worker.onerror = (event) => fail(new EngineError("failed", event.message));
      this.worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
        if (data.type === "ready") resolve();
        else if (data.type === "result") this.take(data.runId)?.resolve(data);
        else if (data.type === "error") {
          const error = new EngineError(data.code, data.message);
          if (data.runId === null) fail(error);
          else this.take(data.runId)?.reject(error);
        }
      };
    });
    this.ready.catch(() => undefined);
    this.send({ type: "init", setup });
  }

  private take(runId: string): Waiting | undefined {
    const found = this.waiting.get(runId);
    this.waiting.delete(runId);
    return found;
  }

  private send(message: ToWorker, buffers: ArrayBuffer[] = []): void {
    this.worker.postMessage(message, buffers);
  }

  ask(job: Job, signal?: AbortSignal): Promise<Reply> {
    if (signal?.aborted) return Promise.reject(new EngineError("cancelled", ""));
    const runId = `${job.kind} ${this.count++}`;
    return new Promise((resolve, reject) => {
      this.waiting.set(runId, { resolve, reject });
      signal?.addEventListener(
        "abort",
        () => {
          if (!this.take(runId)) return;
          this.send({ type: "cancel", runId });
          reject(new EngineError("cancelled", ""));
        },
        { once: true },
      );
      this.send({ type: "run", runId, job }, job.kind === "finish" ? job.parts : []);
    });
  }

  stop(): void {
    this.worker.terminate();
  }
}

export interface Finished {
  result: Result;
  values: Uint8Array;
}

const finished = ({ text, buffers }: Reply): Finished => ({
  result: JSON.parse(text) as Result,
  values: new Uint8Array(buffers[0]!),
});

export class Engine {
  readonly ready: Promise<void>;
  /** Whether results rest on fewer households than usual, because the device is small. */
  readonly small: boolean;
  private readonly members: Member[];

  constructor(site: Site, small: boolean) {
    this.small = small;
    const setup: Setup = {
      base: location.origin,
      pyodide: process.env.NEXT_PUBLIC_PYODIDE!,
      wheel: site.wheel,
      files: site.snapshot,
      build: site.build,
      versions: site.versions,
      households: small ? FEWER_HOUSEHOLDS : site.households,
    };
    // Each worker holds its own copy of Python, which is a lot for a phone.
    const most = matchMedia("(pointer: coarse)").matches ? MOST_WORKERS / 2 : MOST_WORKERS;
    const size = small ? 1 : Math.max(1, Math.min(most, navigator.hardwareConcurrency - 1));
    this.members = Array.from({ length: size }, (_, place) => new Member(setup, place));
    this.ready = this.members[0]!.ready;
  }

  /**
   * The central run first, then a rough range from the first runs, and at last everything:
   * ranges, causes and what matters most. `early` is called with each unfinished result.
   */
  async run(
    scenario: Scenario,
    signal: AbortSignal,
    early: (found: Finished) => void,
    progress: (share: number) => void,
  ): Promise<Finished> {
    const [lead, ...rest] = this.members as [Member, ...Member[]];
    early(finished(await lead.ask({ kind: "central", scenario }, signal)));
    const { runs } = scenario.uncertainty;
    const left = Array.from({ length: Math.ceil(runs / RUNS_AT_ONCE) }, (_, part) =>
      Array.from(
        { length: Math.min(RUNS_AT_ONCE, runs - part * RUNS_AT_ONCE) },
        (_, place) => part * RUNS_AT_ONCE + place,
      ),
    );
    const parts: ArrayBuffer[] = new Array<ArrayBuffer>(left.length);
    const total = left.length;
    let done = 0;
    let next = 0;
    const work = async (member: Member, until = total) => {
      await member.ready;
      while (next < until) {
        const place = next++;
        const reply = await member.ask({ kind: "part", scenario, numbers: left[place]! }, signal);
        parts[place] = reply.buffers[0]!;
        progress(++done / total);
        if (done === FIRST_RANGE_PARTS && done < total) void roughly();
      }
    };
    const roughly = async () => {
      // Copies, because the finished result needs the same parts again.
      const some = parts.filter(Boolean).map((part) => part.slice(0));
      const job: Job = { kind: "finish", scenario, parts: some, causes: "null" };
      const found = await lead.ask(job, signal).catch(() => null);
      if (found && done < total) early(finished(found));
    };
    // A helper that can't start isn't needed: the others do its share.
    const helpers = rest.map((member) =>
      member.ready.then(
        () => work(member),
        () => undefined,
      ),
    );
    // The rough range comes first, because visitors wait for it.
    await work(lead, Math.min(FIRST_RANGE_PARTS, total));
    const causes = (await lead.ask({ kind: "causes", scenario }, signal)).text;
    await Promise.all([work(lead), ...helpers]);
    return finished(await lead.ask({ kind: "finish", scenario, parts, causes }, signal));
  }

  /** One run without ranges, such as the same scenario without its policies. */
  async central(scenario: Scenario): Promise<Finished> {
    return finished(await this.members[0]!.ask({ kind: "central", scenario }));
  }

  async similar(scenario: Scenario, profile: Record<string, number>): Promise<Similar> {
    const reply = await this.members.at(-1)!.ask({ kind: "similar", scenario, profile });
    return JSON.parse(reply.text) as Similar;
  }

  async follow(scenario: Scenario, household: number): Promise<HouseholdPath> {
    const reply = await this.members.at(-1)!.ask({ kind: "follow", scenario, household });
    return JSON.parse(reply.text) as HouseholdPath;
  }

  stop(): void {
    this.members.forEach((member) => member.stop());
  }
}

/** Whether this device should run on fewer households. */
export function smallDevice(): boolean {
  const { deviceMemory } = navigator as { deviceMemory?: number };
  return deviceMemory !== undefined && deviceMemory < LOW_MEMORY_GB;
}
