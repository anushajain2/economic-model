/** Runs the engine in the visitor's browser, with the same Python code as everywhere else. */

import type { FromWorker, Job, Setup, ToWorker } from "@/lib/protocol";
import type { Versions } from "@/lib/types";

/** The few parts of Pyodide used here. */
interface Pyodide {
  loadPackage(names: string[]): Promise<unknown>;
  unpackArchive(content: ArrayBuffer, format: string, options: { extractDir: string }): void;
  runPython(code: string): unknown;
  globals: { get(name: string): Call };
  toPy(value: unknown): unknown;
}
type Call = (...values: unknown[]) => Proxy;
interface Proxy {
  toJs(options?: { create_pyproxies: boolean }): unknown;
  destroy(): void;
}

const FOLDER = "/ripple";
const START = `
import json, sys
sys.path.insert(0, "${FOLDER}")
from ripple_engine.browser import Session
from ripple_engine.conventions import ENGINE_VERSION
from ripple_engine.scenario import ScenarioError
from pydantic import ValidationError

session = None

def start(files, registry, households):
    global session
    session = Session({name: bytes(content) for name, content in files.items()}, registry, households)
    return [json.dumps(session.snapshot.meta.versions.model_dump() | {"engine": ENGINE_VERSION})]

def run(method, *values):
    try:
        found = getattr(session, method)(*values)
    except (ScenarioError, ValidationError) as error:
        return ["scenario", str(error)]
    return ["ok", *found] if isinstance(found, tuple) else ["ok", found]
`;

const post = (message: FromWorker, buffers: ArrayBuffer[] = []) =>
  (self as unknown as Worker).postMessage(message, buffers);
const cancelled = new Set<string>();
let engine: Promise<Pyodide> | null = null;

async function get(url: string): Promise<ArrayBuffer> {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`${url} can't be loaded (${answer.status})`);
  return answer.arrayBuffer();
}

async function load(setup: Setup): Promise<Pyodide> {
  const home = `${setup.base}/pyodide/${setup.pyodide}/`;
  const data = (name: string) => get(`${setup.base}/data/${name}?v=${setup.build}`);
  const names = setup.files.filter((name) => name !== "registry.json");
  // Everything is fetched at once: the files don't depend on Python being ready.
  const files = Promise.all(names.map((name) => data(`snapshot/${name}`)));
  const registry = data("snapshot/registry.json");
  const wheel = data(`engine/${setup.wheel}`);
  files.catch(() => undefined);
  registry.catch(() => undefined);
  wheel.catch(() => undefined);
  const address = `${home}pyodide.mjs`;
  const { loadPyodide } = (await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ address)) as {
    loadPyodide(options: { indexURL: string }): Promise<Pyodide>;
  };
  const python = await loadPyodide({ indexURL: home });
  await python.loadPackage(["numpy", "pydantic"]);
  python.unpackArchive(await wheel, "wheel", { extractDir: FOLDER });
  python.runPython(START);
  const contents = new Map(
    (await files).map((content, place) => [names[place]!, new Uint8Array(content)]),
  );
  const start = python.globals.get("start");
  const [found] = plain(
    start(python.toPy(contents), new TextDecoder().decode(await registry), setup.households),
  ) as [string];
  const versions = JSON.parse(found) as Versions;
  const wrong = (Object.keys(versions) as (keyof Versions)[]).filter(
    (name) => versions[name] !== setup.versions[name],
  );
  if (wrong.length) {
    post({ type: "error", runId: null, code: "version", message: "A newer version is available." });
    throw new Error("version");
  }
  post({ type: "ready", versions });
  return python;
}

function plain(value: Proxy): unknown[] {
  const found = value.toJs({ create_pyproxies: false }) as unknown[];
  value.destroy();
  return found;
}

const bufferOf = (bytes: Uint8Array) => bytes.slice().buffer;

function inputs(python: Pyodide, job: Job): unknown[] {
  switch (job.kind) {
    case "part":
      return [python.toPy(job.numbers)];
    case "finish":
      return [python.toPy(job.parts.map((part) => new Uint8Array(part))), job.causes];
    case "similar":
      return [JSON.stringify(job.profile)];
    case "follow":
      return [job.household];
    default:
      return [];
  }
}

async function run(runId: string, job: Job): Promise<void> {
  const python = await engine!;
  // Lets a cancel message that is already waiting arrive first.
  await new Promise((next) => setTimeout(next, 0));
  if (cancelled.has(runId)) return;
  const method = python.globals.get("run");
  const [state, ...found] = plain(
    method(job.kind, JSON.stringify(job.scenario), ...inputs(python, job)),
  );
  if (state !== "ok") {
    post({ type: "error", runId, code: "scenario", message: String(found[0]) });
    return;
  }
  const buffers = found.filter((one) => one instanceof Uint8Array).map(bufferOf);
  const text = found.find((one) => typeof one === "string") ?? "";
  post({ type: "result", runId, text: text as string, buffers }, buffers);
}

let queue: Promise<void> = Promise.resolve();

self.onmessage = ({ data: message }: MessageEvent<ToWorker>) => {
  if (message.type === "init") {
    engine = load(message.setup);
    engine.catch((error: Error) => {
      if (error.message !== "version") {
        post({ type: "error", runId: null, code: "failed", message: error.message });
      }
    });
  } else if (message.type === "cancel") {
    cancelled.add(message.runId);
  } else {
    const { runId, job } = message;
    queue = queue
      .then(() => run(runId, job))
      .catch((error: unknown) => {
        post({ type: "error", runId, code: "failed", message: String(error) });
      });
  }
};
