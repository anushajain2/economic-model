import { readFileSync } from "node:fs";
import type { NextConfig } from "next";
import { buildWorker } from "./scripts/worker.mjs";

const pyodide = JSON.parse(readFileSync("node_modules/pyodide/package.json", "utf8")) as { version: string };

const config: NextConfig = {
  output: "export",
  trailingSlash: false,
  images: { unoptimized: true },
  reactStrictMode: true,
  env: { NEXT_PUBLIC_PYODIDE: pyodide.version, NEXT_PUBLIC_WORKER: buildWorker() },
};

export default config;
