import type { Metadata } from "next";
import { LoadSite } from "@/components/LoadSite";
import { checksFile } from "@/lib/files";

export const metadata: Metadata = { title: "Checks" };

const EVENTS = [
  { id: "payments", title: "Payments to households in 2020", asks: "Do simulated households spend about as much of the money as real ones did?" },
  { id: "lockdown", title: "Lockdown in April 2020", asks: "When people stop spending, do the same industries lose jobs?" },
  { id: "petrol", title: "The rise in petrol prices in 2022", asks: "Do prices rise most where transport matters most?" },
  { id: "washing_machines", title: "The tariff on washing machines in 2018", asks: "Does the price of appliances move as it did?" },
  { id: "tellers", title: "Cash machines and bank tellers", asks: "Do jobs survive when machines take over part of the work?" },
];

const percent = (share: number) => `${(100 * share).toFixed(1).replace("-", "\u2212")}%`;

export default function Page() {
  const { reality, heldOut } = checksFile();
  const done = reality?.length ?? 0;
  const waiting = EVENTS.filter((one) => !reality?.some((done) => done.id === one.id));
  return (
    <>
      <LoadSite />
      <h1>Does it match what happened?</h1>
      <p className="mt-3 max-w-2xl text-ink-2">
        Ripple is compared with past events, measured from raw data. The rules for passing are set before the results are seen, and failed checks stay on this page.
      </p>
      <div className="mt-6 space-y-4">
        <section className="card">
          <h2>Past events</h2>
          {done > 0 && (
            <ul className="mt-3 divide-y divide-line">
              {reality!.map((one) => (
                <li key={one.id} className="py-4">
                  <h3>{one.name}: {one.passed ? "passed" : "failed"}</h3>
                  <p className="mt-1 max-w-2xl text-sm text-ink-2">{one.rule}</p>
                  <table className="mt-2 text-sm">
                    <thead><tr><th className="pr-6 text-left">Change or share</th><th className="pr-6 text-right">Ripple</th><th className="text-right">Measured</th></tr></thead>
                    <tbody>
                      {one.rows.map((row) => (
                        <tr key={row.what}>
                          <th scope="row" className="pr-6 text-left font-normal">{row.what}</th>
                          <td className="pr-6 text-right">{percent(row.model)}</td>
                          <td className="text-right">
                            {percent(row.measured)}
                            {row.low !== null && row.high !== null && <span className="text-ink-2"> ({percent(row.low)} to {percent(row.high)})</span>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {one.explanation && <p className="mt-2 max-w-2xl text-sm">{one.explanation}</p>}
                </li>
              ))}
            </ul>
          )}
          {waiting.length > 0 && (
            <>
              <p className="mt-3">
                {done > 0
                  ? "These have not been run yet, because they need more data:"
                  : "These checks have not been run yet, because they need real data. Until then, nothing here shows that the model is right. This is what they will ask:"}
              </p>
              <ul className="mt-3 space-y-2 text-sm">
                {waiting.map((one) => <li key={one.id}><strong>{one.title}.</strong> {one.asks}</li>)}
              </ul>
            </>
          )}
        </section>
        <section className="card">
          <h2>A survey year kept aside</h2>
          <p className="mt-2">
            {heldOut === null
              ? "How households react is compared with a year of survey data that was never used to build the model. This has not been run yet."
              : heldOut.passed
                ? "Simulated households react like those in a year of survey data that was never used to build the model."
                : "Simulated households do not react like those in the survey year kept aside. Treat results about households with care."}
          </p>
        </section>
      </div>
    </>
  );
}
