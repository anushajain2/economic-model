/** Messages between the page and the workers that run the engine. */

import type { Scenario, Versions } from "./types";

export interface Setup {
  base: string;
  /** The version of Python for browsers, which is also its folder. */
  pyodide: string;
  wheel: string;
  files: string[];
  build: string;
  versions: Versions;
  households: number;
}

export type Job =
  | { kind: "central"; scenario: Scenario }
  | { kind: "part"; scenario: Scenario; numbers: number[] }
  | { kind: "causes"; scenario: Scenario }
  | { kind: "finish"; scenario: Scenario; parts: ArrayBuffer[]; causes: string }
  | { kind: "similar"; scenario: Scenario; profile: Record<string, number> }
  | { kind: "follow"; scenario: Scenario; household: number };

export type ToWorker =
  | { type: "init"; setup: Setup }
  | { type: "run"; runId: string; job: Job }
  | { type: "cancel"; runId: string };

export type FromWorker =
  | { type: "ready"; versions: Versions }
  | { type: "progress"; runId: string; done: number }
  // Buffers are handed over, not copied.
  | { type: "result"; runId: string; text: string; buffers: ArrayBuffer[] }
  | { type: "error"; runId: string | null; code: "version" | "scenario" | "failed"; message: string };
