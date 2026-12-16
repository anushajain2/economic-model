/** The files the website loads. They are written by `tools/web_data.py` and the engine. */

export type View = "baseline" | "scenario" | "diff";
export type LeafKind = "data" | "trial" | "reasoning" | "assumption";

export interface Versions {
  data: string;
  trials: string;
  behaviour: string;
  engine: string;
}

export interface AiOverride {
  occupation: string | null;
  industry: string | null;
  spread: number;
  years_to_peak: number;
}

export interface CompanyShares {
  layoffs: number;
  freezes: number;
  redeployment: number;
  prices: number;
  raises: number;
  investment: number;
}

export type Behaviour = "lean" | "reasoned_default" | "grow" | "freeze_hiring" | "custom";

export interface RevenueUse {
  equal_payment_per_adult: number;
  displaced_worker_payment: number;
  wage_subsidy: number;
  retraining: number;
  deficit_reduction: number;
}

export interface Policy {
  corporate_tax: { mode: "relative" | "points"; change: number };
  ai_usage_tax: number;
  revenue_use: RevenueUse;
  unemployment_benefits: { formula_scale: number; max_weeks_scale: number };
}

export interface Scenario {
  scenario: string;
  label: string;
  version: Versions;
  start: string;
  horizon_quarters: number;
  ai: {
    evidence: "tested_only" | "tested_and_reasoned";
    spread: number;
    years_to_peak: number;
    ai_cost_scale: number;
    overrides: AiOverride[];
  };
  companies: { behaviour: Behaviour; custom: CompanyShares | null };
  new_work_per_job_automated: number;
  policy: Policy;
  uncertainty: { runs: number; seed: number };
}

export interface Tile {
  name: string;
  label: string;
  id: string;
  unit: string;
  view: View;
  quarter: number;
  central: number;
  low: number | null;
  high: number | null;
  outside: boolean;
  baseline: number;
}

export interface Ranking {
  method: string;
  fit: number | null;
  top: { id: string; label: string; effect: number }[];
}

/** `result.json` */
export interface Result {
  scenario: Scenario;
  token: string;
  hash: string;
  versions: Versions;
  seed: number;
  runs: number;
  placeholder: boolean;
  noise: Record<string, number> | null;
  tiles: Tile[];
  causes: Record<string, Record<string, number>> | null;
  cause_labels: Record<string, string>;
  drivers: Record<string, Ranking> | null;
}

export interface Coded {
  code: string;
  label: string;
}

export interface RegistryEntry {
  id: string;
  label: string;
  value: number;
  range: [number, number] | null;
  distribution: string | null;
  basis: "data" | "law" | "measurement" | "reasoning";
  reference: string;
  placeholder: boolean;
}

export interface Preset {
  name: string;
  label: string;
  question: string;
  look_at: string[];
  token: string;
  scenario: Scenario;
}

/** `site.json` */
export interface Site {
  build: string;
  versions: Versions;
  placeholder: boolean;
  baseYear: number;
  presets: Preset[];
  keys: Record<string, Coded[]>;
  /** The choices for describing a household; a choice's place is its code. */
  profile: Record<"kind" | "youngest_child" | "tenure" | "income_fifth" | "cushion" | "area", string[]>;
  causeLabels: Record<string, string>;
  driverLabels: Record<string, string>;
  registry: RegistryEntry[];
  sources: { id: string; title: string; type: string; release: string }[];
  arrays: Record<string, { sources: string[]; placeholder: boolean }>;
  limits: {
    yearsToPeak: [number, number];
    aiCostScale: [number, number];
    benefitScale: [number, number];
    highestCorporateTax: number;
    horizonQuarters: number;
  };
  runs: number;
  households: number;
  fewestSimilar: number;
  wheel: string;
  snapshot: string[];
}

export interface GraphNode {
  id: string;
  label: string;
  unit: string | null;
  kind: "computed" | LeafKind;
  formula_words: string;
  formula_tex: string | null;
  inputs: string[];
  start: string[];
  leaf: { kind: LeafKind; ref: string; url: string | null } | null;
}

/** `graph.json` */
export interface GraphFile {
  engine: string;
  nodes: GraphNode[];
}

export type TaskStatus = "tested" | "reasoned" | "physical";

export interface JobTask {
  label: string;
  activity: string;
  share: number;
  saving: number;
  status: TaskStatus;
}

export interface Job {
  code: string;
  label: string;
  /** Everyday titles of people in this occupation. */
  titles: string[];
  saving: [number, number, number];
  jobs: number;
  pay: number;
  helped: JobTask[];
  untouched: JobTask[];
  moves: { to: string; share: number; pay: number }[];
}

export interface TrialActivity {
  code: string;
  label: string;
  status: TaskStatus;
  saving: [number, number, number];
  samples: {
    id: string;
    workOrder: string;
    guide: string;
    attempts: {
      system: string;
      output: string;
      grades: {
        grader_kind: string;
        rating: string;
        check_minutes: number;
        fix_minutes: number;
      }[];
    }[];
  }[];
}

export interface Checks {
  reality:
    | {
        id: string;
        name: string;
        rule: string;
        passed: boolean;
        explanation: string;
        rows: { what: string; model: number; measured: number; low: number | null; high: number | null }[];
      }[]
    | null;
  heldOut: { passed: boolean } | null;
}

export interface Similar {
  example: number;
  households: number;
  stands_for: number;
  ignored: string[];
  fixed_costs: number;
  flexible_spending: number;
  months_of_savings: number | null;
  weekly_benefit: number;
  benefit_weeks: number;
  laid_off_share: number;
  paths: Record<string, number>;
  income_change: number[];
  spending_change: number[];
}

export interface HouseholdQuarter {
  quarter: number;
  adults: {
    status: number;
    industry: number;
    occupation: number;
    state: number;
    paid: number;
    laid_off: boolean;
  }[];
  income: Record<string, number>;
  taxes: Record<string, number>;
  spending: number[];
  savings: number;
  credit_used: number;
  arrears: number;
  situations: number[];
}

export interface HouseholdPath {
  household: number;
  baseline: HouseholdQuarter[];
  scenario: HouseholdQuarter[];
}
