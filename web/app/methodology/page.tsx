import type { Metadata } from "next";
import Link from "next/link";
import { siteFile } from "@/lib/files";

export const metadata: Metadata = { title: "How it works" };

const STEPS = [
  { title: "What AI can do", text: "Every occupation is a list of tasks. Work samples show how much time AI saves on each kind of task, after checking and fixing. Licences, risk and face-to-face work hold it back." },
  { title: "What companies do", text: "AI spreads a little each quarter, faster where it pays off and where companies are ready. Companies use the savings for lower prices, raises, investment or profit, and deal with freed-up jobs by layoffs, by not replacing people who leave, or by moving people." },
  { title: "How it moves through supply chains", text: "Companies buy from each other. A lower price in one industry lowers costs in the next, and less demand in one means fewer orders for its suppliers." },
  { title: "Who finds work", text: "People who lose a job look for another one, near the work they know. How fast that goes depends on how many others are looking and how many jobs are open in their state." },
  { title: "What households do", text: "Simulated households have rent, loans, children and savings. They decide what to cut, whether to take a lower-paid job, retrain, move or stop looking." },
  { title: "What the government collects and pays", text: "Taxes and benefits follow the written law, household by household and company by company." },
];

const LIMITS = [
  "Interest rates stay the same. A central bank might change them, and that would change the results.",
  "Robots aren't included, only software.",
  "Nobody knows which new kinds of jobs will appear. The default is none, and you can change it.",
  "Immigration, births and house prices don't change.",
  "Small differences between two scenarios can be luck, because layoffs and hiring are partly a draw of lots.",
];

export default function Page() {
  const { placeholder } = siteFile();
  return (
    <div className="max-w-3xl space-y-6">
      <h1>How Ripple works</h1>
      <p className="text-lg text-ink-2">
        Ripple runs the same small economy twice, once with your changes and once without, and shows the difference. Both follow the same people, quarter by quarter, for five years.
      </p>
      {placeholder && (
        <p className="rounded-lg border border-notice-line bg-notice p-3 text-sm">
          The site is running on a made-up example economy for now. The method is the one described here, but the results say nothing about the real United States.
        </p>
      )}
      <section className="space-y-3">
        <h2>What happens in each quarter</h2>
        <ol className="space-y-3">
          {STEPS.map((one) => <li key={one.title} className="card"><h3>{one.title}</h3><p className="mt-1 text-sm">{one.text}</p></li>)}
        </ol>
        <p>Every dollar that someone spends, someone else receives. The model checks this in every quarter and stops if it doesn&apos;t add up.</p>
      </section>
      <section className="space-y-3">
        <h2>Where the numbers come from</h2>
        <p>
          Raw public data, the text of the law, posted prices, Ripple&apos;s own AI trials, or an argument written down for anyone to challenge. Results from other people&apos;s studies aren&apos;t used. <Link className="link" href="/registry">See every assumption</Link>.
        </p>
      </section>
      <section className="space-y-3">
        <h2>Why there are ranges</h2>
        <p>
          Many inputs are uncertain. Ripple runs each scenario many times with different plausible inputs and shows where most results land. The range covers what we know we don&apos;t know. It can&apos;t cover mistakes in the model itself.
        </p>
      </section>
      <section className="space-y-3">
        <h2>What it leaves out</h2>
        <ul className="list-disc space-y-1 pl-5">{LIMITS.map((one) => <li key={one}>{one}</li>)}</ul>
      </section>
    </div>
  );
}
