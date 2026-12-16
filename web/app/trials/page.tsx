import type { Metadata } from "next";
import Link from "next/link";
import { LoadSite } from "@/components/LoadSite";
import { Num } from "@/components/Num";
import { MadeUp } from "@/components/Shell";
import { siteFile, trialsFile } from "@/lib/files";
import { STATUS } from "@/lib/words";

export const metadata: Metadata = { title: "AI trials" };

export default function Page() {
  const trials = trialsFile();
  const run = trials.some((one) => one.samples.length > 0);
  return (
    <>
      <LoadSite />
      <MadeUp placeholder={siteFile().placeholder} />
      <h1>How much time does AI really save?</h1>
      <p className="mt-3 max-w-2xl text-ink-2">
        Ripple measures this itself. AI systems get real work samples, people and other systems grade what they make, and the time to check and fix it is subtracted from the time saved.
      </p>
      {!run && <p className="card mt-4">No trials have been run yet. The savings below are stand-ins.</p>}
      <div className="card mt-6 overflow-x-auto" tabIndex={0} role="region" aria-label="Work activities, as a table">
        <table className="data-table">
          <thead>
            <tr><th scope="col">Kind of work</th><th scope="col">How we know</th><th scope="col" className="right">Time saved</th><th scope="col" className="right">Likely range</th></tr>
          </thead>
          <tbody>
            {trials.map(({ code, label, status, saving: [low, middle, high] }) => (
              <tr key={code}>
                <th scope="row"><Link className="link" href={`/trials/${code}`}>{label}</Link></th>
                <td>{STATUS[status]}</td>
                <td className="right"><Num id="data.exposure.activity_saving" value={middle} unit="fraction" view="scenario" /></td>
                <td className="right"><Num id="data.exposure.activity_saving" value={low} unit="fraction" view="scenario" figures={2} /> to <Num id="data.exposure.activity_saving" value={high} unit="fraction" view="scenario" figures={2} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
