"use client";

import { useId, type ReactNode } from "react";
import { Num } from "./Num";

interface Props {
  label: string;
  /** The setting this changes, so that its number opens the panel too. */
  id: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  unit?: string | null;
  marks?: [string, string];
  help?: ReactNode;
  onChange: (value: number) => void;
}

/** One setting: its name, its value and a slider that works with a finger, a mouse or keys. */
export function Slider({ label, id, value, min = 0, max = 1, step = 0.05, unit = "fraction", marks, help, onChange }: Props) {
  const name = useId();
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <label htmlFor={name}>{label}</label>
        <Num id={id} value={value} unit={unit} view="scenario" className="font-semibold" />
      </div>
      <input
        id={name}
        type="range"
        className="h-8 w-full accent-[var(--accent)]"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={unit === "fraction" ? `${Math.round(value * 100)} percent` : undefined}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      {marks && (
        <div className="flex justify-between text-xs text-ink-2" aria-hidden>
          <span>{marks[0]}</span>
          <span>{marks[1]}</span>
        </div>
      )}
      {help && <p className="text-xs text-ink-2">{help}</p>}
    </div>
  );
}
