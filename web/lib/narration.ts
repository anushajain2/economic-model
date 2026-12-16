/**
 * Explain a number in plain English, with the engine's own rules: text holds placeholders such
 * as {{n1}}, a language model never sees a value, and any text that could mislead is refused.
 */

import type { GraphNode, View } from "./types";
import { type RunValues, type Step } from "./trace";

export const MOST_WORDS = 120;
export const TOP_CAUSES = 3;
export const TOP_ASSUMPTIONS = 2;
// The smallest change that isn't rounding: of the size of the number, and in dollars.
const ROUNDING = 1e-6;
const ROUNDING_DOLLARS = 1;

export interface NarrationNode {
  key: string;
  id: string;
  quarter: number;
  label: string;
  unit: string | null;
  formula: string;
  /** The change from the baseline; 0 if unchanged. */
  value: number;
}

export interface Subgraph {
  result: NarrationNode;
  inputs: NarrationNode[];
  assumptions: NarrationNode[];
  kind: GraphNode["kind"];
}

/** What the language model is told, and what its text is checked against. No values. */
export interface NarrationRequest {
  result: RequestNode;
  inputs: RequestNode[];
  assumptions: string[];
  inputs_are_measured_causes: boolean;
}

/** The same without words, which is all that leaves the browser. */
export interface Outline {
  result: { id: string; direction: "rose" | "fell" };
  inputs: { id: string; direction: "rose" | "fell" }[];
  assumptions: string[];
}

export interface RequestNode {
  placeholder: string;
  label: string;
  unit: string | null;
  formula: string;
  direction: "rose" | "fell";
}

const direction = (value: number): "rose" | "fell" => (value < 0 ? "fell" : "rose");

export function change(values: RunValues, { id, quarter }: Step): number {
  const value = values.value(id, "diff" satisfies View, quarter) ?? 0;
  const size = Math.abs(values.value(id, "baseline", quarter) ?? 0);
  const money = values.graph.find(id).node.unit?.startsWith("dollars") ?? false;
  return Math.abs(value) > Math.max(ROUNDING * size, money ? ROUNDING_DOLLARS : 0) ? value : 0;
}

/**
 * Inputs that changed. They can have different units, so they aren't ranked against each other:
 * each takes a turn in the formula's order, offering its biggest change first.
 */
export function changedInputs(values: RunValues, id: string, quarter: number): Step[] {
  const turns = values.graph.inputs(id, quarter).flatMap((step) => {
    if (values.graph.find(step.id).node.kind !== "computed") return [];
    const members = step.id.endsWith(".*") ? values.members(step.id.slice(0, -2)) : [step.id];
    return [
      members
        .map((one) => ({ id: one, quarter: step.quarter }))
        .filter((one) => change(values, one) !== 0)
        .sort((a, b) => Math.abs(change(values, b)) - Math.abs(change(values, a))),
    ];
  });
  const longest = Math.max(0, ...turns.map((turn) => turn.length));
  return Array.from({ length: longest }, (_, place) => turns.flatMap((turn) => turn[place] ?? [])).flat();
}

export function subgraph(
  values: RunValues,
  id: string,
  quarter: number,
  influential: string[] = [],
): Subgraph {
  const inputs = changedInputs(values, id, quarter).slice(0, TOP_CAUSES);
  const rank = (one: string) => {
    const place = influential.indexOf(one);
    return place < 0 ? influential.length : place;
  };
  const behind = values.graph
    .chain(id)
    .filter((one) => ["assumption", "reasoning"].includes(values.graph.find(one).node.kind))
    .sort((a, b) => rank(a) - rank(b))
    .filter((one) => one !== id)
    .slice(0, TOP_ASSUMPTIONS);
  const nodes = [{ id, quarter }, ...inputs, ...behind.map((one) => ({ id: one, quarter }))].map(
    (step, place): NarrationNode => {
      const { node } = values.graph.find(step.id);
      return {
        key: `n${place + 1}`,
        ...step,
        label: values.label(step.id),
        unit: node.unit,
        formula: node.formula_words,
        value: node.kind === "computed" ? change(values, step) : 0,
      };
    },
  );
  return {
    result: nodes[0]!,
    inputs: nodes.slice(1, 1 + inputs.length),
    assumptions: nodes.slice(1 + inputs.length),
    kind: values.graph.find(id).node.kind,
  };
}

export function requestOf(found: Subgraph): NarrationRequest {
  const describe = (node: NarrationNode): RequestNode => ({
    placeholder: `{{${node.key}}}`,
    label: node.label,
    unit: node.unit,
    formula: node.formula,
    direction: direction(node.value),
  });
  return {
    result: describe(found.result),
    inputs: found.inputs.map(describe),
    assumptions: found.assumptions.map((node) => node.label),
    inputs_are_measured_causes: false,
  };
}

export function outlineOf({ result, inputs, assumptions }: Subgraph): Outline {
  const moved = ({ id, value }: NarrationNode) => ({ id, direction: direction(value) });
  return { result: moved(result), inputs: inputs.map(moved), assumptions: assumptions.map(({ id }) => id) };
}

/** The request that an outline stands for: the same as `requestOf` gives for its numbers. */
export function outlineRequest(
  { result, inputs, assumptions }: Outline,
  names: Pick<RunValues, "label" | "graph">,
): NarrationRequest {
  const describe = ({ id, direction: way }: Outline["result"], place: number): RequestNode => {
    const { node } = names.graph.find(id);
    return {
      placeholder: `{{n${place + 1}}}`,
      label: names.label(id),
      unit: node.unit,
      formula: node.formula_words,
      direction: way,
    };
  };
  return {
    result: describe(result, 0),
    inputs: inputs.map((one, place) => describe(one, place + 1)),
    assumptions: assumptions.map((id) => names.label(id)),
    inputs_are_measured_causes: false,
  };
}

// --- ready-made sentences ---

const midSentence = (label: string) =>
  /^[A-Z]{2}/.test(label) ? label : label.charAt(0).toLowerCase() + label.slice(1);

const join = (parts: string[]) =>
  parts.length < 2 ? (parts[0] ?? "") : `${parts.slice(0, -1).join(", ")}, and ${parts.at(-1)}`;

const SOURCES: Record<string, string> = {
  data: "this comes straight from source data, listed in this panel.",
  trial: "this was measured by giving AI systems real work samples.",
  reasoning: "this comes from written reasoning, shown in this panel.",
  assumption: "this is an assumption, not a measurement.",
};

export function fromTemplate({ result, inputs, assumptions, kind }: Subgraph): string {
  if (kind !== "computed") return `${result.label}: ${SOURCES[kind]}`;
  let text = `${result.label}: no change from the baseline.`;
  if (result.value !== 0) {
    text = `${result.label} ${direction(result.value)} by {{${result.key}}}.`;
    const parts = inputs.map(
      (one) => `${midSentence(one.label)}, which ${direction(one.value)} by {{${one.key}}}`,
    );
    if (parts.length) text += ` This is worked out from ${join(parts)}.`;
  }
  if (assumptions.length) {
    const labels = assumptions.map((one) => midSentence(one.label)).join("; ");
    text += ` It also rests on these assumptions: ${labels}.`;
  }
  return text;
}

// --- checking a model's text ---

const PLACEHOLDER = /\{\{(n\d+)\}\}/g;
const NUMBER_WORDS =
  /\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|dozens?|hundreds?|thousands?|millions?|billions?|trillions?|half|halved|halves|twice|doubled?|doubles|tripled?|triples|percent|per cent|percentage)\b/i;
const CAUSE_WORDS =
  /\b(?:because|due to|caused?|causes|causing|led to|leads to|driven by|drove|thanks to|as a result|result of|owing to)\b/i;
const RISING = "rose|rises?|risen|grew|grows?|grown|increase[sd]?|climb(?:s|ed)?|gain(?:s|ed)?";
const FALLING =
  "fell|falls?|fallen|drop(?:s|ped)?|decline[sd]?|decrease[sd]?|shr[aiu]nks?|lost|loses?";
const DIRECTIONS = new RegExp(`\\b(?:(?<up>${RISING})|(?<down>${FALLING}))\\b`, "gi");
const OUTSIDE_EVIDENCE =
  /\bstudies\b|\bstud(?:y|ies) (?:shows?|finds?|found|suggests?)\b|\bresearch(?:ers)?\b|\baccording to\b|\bsurveys? (?:shows?|finds?|found)\b|\beconomists?\b|\bexperts?\b|\bdata shows?\b|\breport(?:s|ed)?\b|\bon average,? americans\b/i;

const appealsToEvidence = (text: string) => OUTSIDE_EVIDENCE.test(text);

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Why a text can't be shown, or null if it can. */
export function problemWith(text: string, request: NarrationRequest): string | null {
  if (!text.trim()) return "the text is empty";
  if (text.trim().split(/\s+/).length > MOST_WORDS) return `the text has more than ${MOST_WORDS} words`;
  const nodes = [request.result, ...request.inputs];
  const known = new Map(nodes.map((node) => [node.placeholder.slice(2, -2), node.direction]));
  for (const [, key] of text.matchAll(PLACEHOLDER)) {
    if (!known.has(key!)) return `${key} isn't one of the numbers given`;
  }
  // Names such as "Grade 12 teachers" may hold digits or words that are otherwise banned.
  const labels = [...nodes.map((node) => node.label), ...request.assumptions];
  const unnamed = [...new Set(labels)]
    .sort((a, b) => b.length - a.length)
    .reduce((left, label) => left.replace(new RegExp(escape(label), "gi"), " "), text);
  const words = unnamed.replace(PLACEHOLDER, " ");
  if (/[{}]/.test(words)) return "a placeholder is malformed";
  if (/\p{N}/u.test(words)) return "a digit appears outside a placeholder";
  if (/[%$£€]/.test(words)) return "a symbol is written next to a number";
  if (NUMBER_WORDS.test(words)) return "a number word appears";
  if (appealsToEvidence(words)) return "the text appeals to outside evidence";
  if (!request.inputs_are_measured_causes && CAUSE_WORDS.test(words)) {
    return "the text claims a cause that wasn't measured";
  }
  return wrongDirection(unnamed, known) ? "the text gives the wrong direction of change" : null;
}

/** Whether the last verb before any number says it rose when it fell, or the reverse. */
function wrongDirection(text: string, known: Map<string, "rose" | "fell">): boolean {
  let position = 0;
  for (const number of text.matchAll(PLACEHOLDER)) {
    const verb = [...text.slice(position, number.index).matchAll(DIRECTIONS)].at(-1);
    if (verb && (verb.groups?.up !== undefined) !== (known.get(number[1]!) === "rose")) return true;
    position = number.index + number[0].length;
  }
  return false;
}

/** Text and numbers in turn, so that every number can be a link. */
export function pieces(text: string, found: Subgraph): (string | NarrationNode)[] {
  const nodes = new Map(
    [found.result, ...found.inputs, ...found.assumptions].map((node) => [node.key, node]),
  );
  return text.split(/\{\{(n\d+)\}\}/).map((part, place) => (place % 2 ? nodes.get(part)! : part));
}
