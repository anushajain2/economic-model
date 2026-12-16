"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, type ReactNode } from "react";
import { TracePanel } from "./TracePanel";
import { useRipple } from "@/lib/store";

const PAGES = [
  { href: "/s", label: "Change the scenario" },
  { href: "/job", label: "Your job" },
  { href: "/households", label: "Households" },
  { href: "/trials", label: "AI trials" },
  { href: "/checks", label: "Checks" },
  { href: "/methodology", label: "How it works" },
  { href: "/registry", label: "Assumptions" },
];

/** What every page has around it. */
export function Shell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const embedded = path.startsWith("/embed");
  useEffect(() => {
    // Keeps the simulator's files, so that a second visit starts quickly.
    if (process.env.NODE_ENV === "production") void navigator.serviceWorker?.register("/sw.js").catch(() => undefined);
  }, []);
  if (embedded) return <>{children}<TracePanel /></>;
  return (
    <>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-10 focus:bg-surface focus:p-3">Skip to the content</a>
      <header className="border-b border-line bg-surface">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-1 px-4 py-3">
          <Link href="/" className="text-lg font-bold tracking-tight">Ripple</Link>
          <nav aria-label="Pages" className="-mx-2 min-w-0 max-w-full overflow-x-auto">
            <ul className="flex text-sm">
              {PAGES.map(({ href, label }) => (
                <li key={href}>
                  <Link href={href} className="flex min-h-11 items-center px-2 whitespace-nowrap hover:underline aria-[current=page]:font-semibold" aria-current={path === href ? "page" : undefined}>{label}</Link>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-6xl px-4 py-6">{children}</main>
      <footer className="mx-auto max-w-6xl px-4 pt-4 pb-10 text-sm text-ink-2">
        Ripple is a simulation of assumptions, not a forecast. It runs in your browser, and what you enter stays there.
      </footer>
      <TracePanel />
    </>
  );
}

/** Shown wherever results rest on made-up data, so that nobody mistakes them for real ones. */
export function MadeUp({ placeholder }: { placeholder?: boolean }) {
  const site = useRipple((state) => state.site);
  if (!(placeholder ?? site?.placeholder)) return null;
  return (
    <p className="mb-4 rounded-lg border border-notice-line bg-notice p-3 text-sm" data-notice="made-up">
      <strong>These numbers are made up.</strong> Ripple is showing a tiny example economy, not the United States, until real data is loaded.
    </p>
  );
}
