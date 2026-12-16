/**
 * Turn the engine's worker into one plain module file. Next.js starts workers in a way that
 * Python for browsers doesn't support, and this worker imports nothing but types.
 */

import { createHash } from "node:crypto";
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const FROM = fileURLToPath(new URL("../workers/engine.worker.ts", import.meta.url));
const TO = fileURLToPath(new URL("../public/workers/", import.meta.url));

/** Write the file and return its address, which changes whenever the code does. */
export function buildWorker() {
  const { outputText } = ts.transpileModule(readFileSync(FROM, "utf8"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
  });
  if (/^import .*"@\//m.test(outputText)) throw new Error("the engine's worker may only import types");
  const name = `engine.${createHash("sha256").update(outputText).digest("hex").slice(0, 12)}.js`;
  mkdirSync(TO, { recursive: true });
  for (const old of readdirSync(TO)) if (old !== name) rmSync(`${TO}${old}`);
  writeFileSync(`${TO}${name}`, outputText);
  return `/workers/${name}`;
}
