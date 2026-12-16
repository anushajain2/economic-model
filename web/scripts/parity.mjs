/**
 * Run scenarios in Python for browsers, outside a browser, and save what comes out.
 * `python -m tools.web_parity` compares it with ordinary Python.
 */

import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "fflate";
import { loadPyodide } from "pyodide";

const [, , out] = process.argv;
const web = fileURLToPath(new URL("..", import.meta.url));
const data = join(web, "public", "data");
const python = join(web, "public", "pyodide", readdirSync(join(web, "public", "pyodide")).at(-1));
const site = JSON.parse(readFileSync(join(data, "site.json"), "utf8"));

const { scenario: first } = site.presets[0];
// The first preset, the one with the most policies, and one nobody prepared.
const chosen = [
  site.presets[0],
  site.presets.find((one) => one.name === "ai_dividend"),
  { name: "a changed scenario", scenario: { ...first, label: "Your scenario", ai: { ...first.ai, spread: 0.35 }, new_work_per_job_automated: 0.25 } },
].map(({ name, scenario }) => ({
  name,
  scenario,
  token: Buffer.from(deflateSync(new TextEncoder().encode(JSON.stringify(scenario)))).toString("base64url"),
}));

const files = new Map(
  site.snapshot.filter((name) => name !== "registry.json").map((name) => [name, new Uint8Array(readFileSync(join(data, "snapshot", name)))]),
);
const py = await loadPyodide({ indexURL: `${python}/`, stdout: () => undefined });
await py.loadPackage(["numpy", "pydantic"], { messageCallback: () => undefined });
py.unpackArchive(new Uint8Array(readFileSync(join(data, "engine", site.wheel))), "wheel", { extractDir: "/ripple" });
py.globals.set("files", py.toPy(files));
py.globals.set("registry", readFileSync(join(data, "snapshot", "registry.json"), "utf8"));
py.globals.set("households", site.households);
py.runPython(`
import io, sys
sys.path.insert(0, "/ripple")
import numpy as np
from ripple_engine.browser import Session
from ripple_engine.scenario import from_url_token

session = Session({name: bytes(content) for name, content in files.items()}, registry, households)

def run(token):
    result = session._central(from_url_token(token))
    kept = io.BytesIO()
    arrays = {f"baseline/{name}": values for name, values in result.baseline.items()}
    np.savez(kept, **arrays, **{f"scenario/{name}": values for name, values in result.scenario.items()})
    return kept.getvalue()
`);
const run = py.globals.get("run");
chosen.forEach(({ token }, place) => writeFileSync(join(out, `${place}.npz`), run(token).toJs()));
writeFileSync(join(out, "made.json"), JSON.stringify(chosen));
