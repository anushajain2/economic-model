/**
 * Copy Python for the browser into the website, so visitors load it from the site itself.
 * The packages come from Pyodide's own server; each must match the checksum in its lock file.
 */

import { createHash } from "node:crypto";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip"];
const WANTED = ["numpy", "pydantic"];
const TRIES = 4;

const from = dirname(createRequire(import.meta.url).resolve("pyodide"));
const { version } = JSON.parse(await readFile(join(from, "package.json"), "utf8"));
// Each version has its own folder, so visitors' browsers can keep the files for good.
const to = join(dirname(fileURLToPath(import.meta.url)), "..", "public", "pyodide", version);
const lock = JSON.parse(await readFile(join(from, "pyodide-lock.json"), "utf8"));

const key = (name) => name.toLowerCase().replaceAll("_", "-");
const chosen = {};
const add = (name) => {
  const found = key(name);
  if (chosen[found]) return;
  chosen[found] = lock.packages[found];
  chosen[found].depends.forEach(add);
};
WANTED.forEach(add);

const matches = (content, entry) =>
  createHash("sha256").update(content).digest("hex") === entry.sha256;

async function download(entry) {
  const url = `https://cdn.jsdelivr.net/pyodide/v${version}/full/${entry.file_name}`;
  for (let left = TRIES; ; left--) {
    try {
      const answer = await fetch(url);
      if (!answer.ok) throw new Error(`${url}: ${answer.status}`);
      const content = Buffer.from(await answer.arrayBuffer());
      if (!matches(content, entry)) throw new Error(`${entry.file_name} has the wrong checksum`);
      return content;
    } catch (error) {
      if (left <= 1) throw error;
    }
  }
}

await mkdir(to, { recursive: true });
for (const name of CORE) await copyFile(join(from, name), join(to, name));
for (const entry of Object.values(chosen)) {
  const path = join(to, entry.file_name);
  const kept = await readFile(path).catch(() => null);
  if (!kept || !matches(kept, entry)) await writeFile(path, await download(entry));
}
// Only the packages that are here, so a visitor downloads a short list.
await writeFile(join(to, "pyodide-lock.json"), JSON.stringify({ ...lock, packages: chosen }));
console.log(`ready    Pyodide ${version} with ${Object.keys(chosen).join(", ")}`);
