"use client";

import { useState } from "react";
import { Num } from "./Num";
import type { RegistryEntry } from "@/lib/types";
import { BASIS } from "@/lib/words";

/** Every parameter, searchable. */
export function Registry({ entries }: { entries: RegistryEntry[] }) {
  const [wanted, setWanted] = useState("");
  const found = entries.filter((one) => `${one.label} ${BASIS[one.basis]}`.toLowerCase().includes(wanted.trim().toLowerCase()));
  return (
    <section className="card mt-6">
      <label className="block text-sm">Find an assumption<input type="search" className="field mt-1" value={wanted} onChange={(event) => setWanted(event.target.value)} /></label>
      <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Assumptions, as a table">
        <table className="data-table">
          <thead><tr><th scope="col">Assumption</th><th scope="col" className="right">Value used</th><th scope="col" className="right">Could be</th><th scope="col">Rests on</th></tr></thead>
          <tbody>
            {found.map((one) => {
              const shared = { id: `parameter.${one.id}`, unit: null, view: "scenario" } as const;
              return (
                <tr key={one.id}>
                  <th scope="row">{one.label}{one.placeholder && <strong> (stand-in)</strong>}</th>
                  <td className="right"><Num {...shared} value={one.value} /></td>
                  <td className="right">{one.range && <><Num {...shared} value={one.range[0]} /> to <Num {...shared} value={one.range[1]} /></>}</td>
                  <td>{BASIS[one.basis]}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {found.length === 0 && <p className="mt-2 text-sm">No assumption matches.</p>}
    </section>
  );
}
