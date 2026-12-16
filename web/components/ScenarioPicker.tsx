"use client";

import Link from "next/link";
import { useRipple } from "@/lib/store";

/** Which scenario a page about a job or a household looks at. */
export function ScenarioPicker() {
  const { site, scenario, show } = useRipple();
  if (!site || !scenario) return null;
  const preset = site.presets.some((one) => one.name === scenario.scenario);
  return (
    <div className="flex flex-wrap items-end gap-3">
      <label className="block min-w-0 grow text-sm">
        In this scenario
        <select className="field mt-1" value={preset ? scenario.scenario : ""} onChange={(event) => void show(event.target.value)}>
          {!preset && <option value="" disabled>Your own scenario</option>}
          {site.presets.map((one) => <option key={one.name} value={one.name}>{one.label}</option>)}
        </select>
      </label>
      <Link href="/s" className="button">Change it</Link>
    </div>
  );
}
