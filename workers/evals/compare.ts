/** Compare the settings a model gave with the right ones. */

import type { Parsed } from "../../web/lib/api";

const SAME = 1e-4;

/** Every setting by its path, such as `policy.corporate_tax.change`. */
export function flat(content: unknown, path = ""): Map<string, unknown> {
  if (typeof content !== "object" || content === null) return new Map([[path, content]]);
  return new Map(Object.entries(content).flatMap(([name, inner]) => [...flat(inner, path ? `${path}.${name}` : name)]));
}

const same = (a: unknown, b: unknown) =>
  typeof a === "number" && typeof b === "number" ? Math.abs(a - b) < SAME : a === b;

export function sameSettings(given: Parsed, wanted: Parsed): boolean {
  const [a, b] = [flat(given.patch), flat(wanted.patch)];
  return a.size === b.size && [...b].every(([path, value]) => a.has(path) && same(a.get(path), value));
}

/** Settings that the description never asked for. */
export function invented(given: Parsed, wanted: Parsed): string[] {
  const asked = flat(wanted.patch);
  return [...flat(given.patch).keys()].filter((path) => !asked.has(path));
}
