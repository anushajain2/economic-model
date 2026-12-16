"use client";

import type { ReactNode } from "react";
import { Status } from "./ScenarioBuilder";

export function Frame({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="card">
      <h1 className="text-2xl!">{title}</h1>
      <div className="mt-3 space-y-3">{children}</div>
    </section>
  );
}

/** Before the first results are there. */
export function Pending() {
  return (
    <div className="space-y-3">
      <p className="card text-sm text-ink-2">Loading the results…</p>
      <Status />
    </div>
  );
}
