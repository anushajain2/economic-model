import type { Metadata } from "next";
import { LoadSite } from "@/components/LoadSite";
import { Registry } from "@/components/Registry";
import { siteFile } from "@/lib/files";

export const metadata: Metadata = { title: "Assumptions" };

export default function Page() {
  return (
    <>
      <LoadSite />
      <h1>Every assumption in the model</h1>
      <p className="mt-3 max-w-2xl text-ink-2">
        These are the numbers that aren&apos;t read straight from a table of data. Each one says what it rests on. Open a value to read the source or the argument behind it.
      </p>
      <Registry entries={siteFile().registry} />
    </>
  );
}
