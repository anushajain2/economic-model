/**
 * Where every number comes from. The same rules as the engine's own trace module: an input is
 * `a.b.{industry}` (same industry), `a.b.*` (all of them) or `a.b@previous` (last quarter).
 */

import type { Values } from "./npz";
import type { Coded, GraphFile, GraphNode, View } from "./types";

const PREVIOUS = "@previous";
/** How to name all of one kind at once, where "every" and its name doesn't read well. */
const ALL: Record<string, string> = {
  fifth: "each income group",
  kind: "each kind of household",
  path: "in each situation",
};

export class TraceError extends Error {}

export interface Found {
  node: GraphNode;
  family: string;
  /** The kind of key, such as `industry`, and this number's own code. */
  key: string | null;
  code: string | null;
}

export interface Step {
  id: string;
  quarter: number;
  /** For a number about only some people: which ones, and its value. */
  note?: string;
  value?: number;
}

export class Graph {
  readonly nodes = new Map<string, { node: GraphNode; key: string | null }>();

  constructor(file: GraphFile) {
    for (const node of file.nodes) {
      const match = /^(.*?)(?:\.\{([a-z_]+)\})?$/.exec(node.id)!;
      this.nodes.set(match[1]!, { node, key: match[2] ?? null });
    }
  }

  find(id: string): Found {
    const whole = this.nodes.get(id);
    if (whole && whole.key === null) return { node: whole.node, family: id, key: null, code: null };
    // Codes such as `15-1252` hold no dots, so the key is whatever follows the last one.
    const dot = id.lastIndexOf(".");
    const family = id.slice(0, dot);
    const part = this.nodes.get(family);
    if (part && part.key !== null) {
      return { node: part.node, family, key: part.key, code: id.slice(dot + 1) };
    }
    throw new TraceError(`no number has the id ${id}`);
  }

  has(id: string): boolean {
    try {
      this.find(id);
      return true;
    } catch {
      return false;
    }
  }

  private fill(id: string, reference: string): string {
    const { key, code } = this.find(id);
    return key === null || code === null ? reference : reference.replace(`{${key}}`, code);
  }

  /** What a number in one quarter was worked out from. Stepping back always ends at sources. */
  inputs(id: string, quarter: number): Step[] {
    const steps: Step[] = [];
    for (const reference of this.find(id).node.inputs) {
      const name = this.fill(id, reference);
      if (!name.endsWith(PREVIOUS)) steps.push({ id: name, quarter });
      else if (quarter > 0) steps.push({ id: name.slice(0, -PREVIOUS.length), quarter: quarter - 1 });
      else {
        const { node } = this.find(name.slice(0, -PREVIOUS.length));
        steps.push(...node.start.map((start) => ({ id: start, quarter: 0 })));
      }
    }
    const seen = new Set<string>();
    return steps.filter(({ id: one, quarter: when }) => {
      const mark = `${one}@${when}`;
      return !seen.has(mark) && seen.add(mark);
    });
  }

  /** The number and everything behind it, nearest first. */
  chain(id: string): string[] {
    const found = new Set<string>();
    const queue = [id];
    while (queue.length) {
      const current = queue.shift()!;
      if (found.has(current)) continue;
      found.add(current);
      const { node } = this.find(current);
      const inputs = node.inputs.map((one) => this.fill(current, one).replace(PREVIOUS, ""));
      const all = (from: boolean) => inputs.filter((_, i) => node.inputs[i]!.endsWith(PREVIOUS) === from);
      queue.push(...all(false), ...all(true), ...node.start);
    }
    return [...found];
  }
}

/** One run's numbers, by id. */
export class RunValues {
  private readonly places: Map<string, Map<string, { place: number; label: string }>>;

  constructor(
    private readonly arrays: Map<string, Values>,
    readonly graph: Graph,
    keys: Record<string, Coded[]>,
  ) {
    this.places = new Map(
      Object.entries(keys).map(([key, items]) => [
        key,
        new Map(items.map(({ code, label }, place) => [code.toLowerCase(), { place, label }])),
      ]),
    );
  }

  get quarters(): number {
    return this.arrays.get("scenario/employment.total")?.shape[0] ?? 0;
  }

  private place(found: Found): { place: number; label: string } | null {
    if (found.key === null || found.code === "*") return null;
    const place = this.places.get(found.key)?.get(found.code!.toLowerCase());
    if (!place) throw new TraceError(`no ${found.key} has the code ${found.code}`);
    return place;
  }

  private read(end: string, id: string, quarter: number): number | null {
    const found = this.graph.find(id);
    const values = this.arrays.get(`${end}/${found.family}`);
    if (!values) return null;
    const columns = values.shape.length > 1 ? values.shape[1]! : 1;
    const value = values.data[quarter * columns + (this.place(found)?.place ?? 0)];
    return value === undefined ? null : value;
  }

  /** null for sources, which a run doesn't record. */
  value(id: string, view: View, quarter: number): number | null {
    return this.read(view, id, quarter);
  }

  /** The likely range of the change, where the runs kept one. */
  range(id: string, quarter: number): [number, number] | null {
    const low = this.read("low", id, quarter);
    const high = this.read("high", id, quarter);
    return low === null || high === null ? null : [low, high];
  }

  series(id: string, view: View): number[] {
    return Array.from({ length: this.quarters }, (_, quarter) => this.value(id, view, quarter) ?? NaN);
  }

  /** The ids in one family, in the order of the data. */
  members(family: string): string[] {
    const found = this.graph.nodes.get(family);
    if (!found) throw new TraceError(`no number has the id ${family}`);
    if (found.key === null) return [family];
    return [...this.places.get(found.key)!.keys()].map((code) => `${family}.${code}`);
  }

  /** In plain words, naming the industry, category and so on. */
  label(id: string): string {
    const found = this.graph.find(id);
    if (found.key === null) return found.node.label;
    const named = this.place(found)?.label ?? ALL[found.key] ?? `every ${found.key.replaceAll("_", " ")}`;
    return found.node.label.replace(`{${found.key}}`, named);
  }

  /** Just the industry's, occupation's or category's own name. */
  name(id: string): string {
    return this.place(this.graph.find(id))?.label ?? this.label(id);
  }
}
