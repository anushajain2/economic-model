import type { Metadata } from "next";
import Link from "next/link";
import { LoadSite } from "@/components/LoadSite";
import { Num } from "@/components/Num";
import { MadeUp } from "@/components/Shell";
import { siteFile, trialsFile } from "@/lib/files";
import { STATUS } from "@/lib/words";

interface Props {
  params: Promise<{ activity: string }>;
}

export const dynamicParams = false;
export const generateStaticParams = () => trialsFile().map(({ code }) => ({ activity: code }));

const find = async ({ params }: Props) => {
  const { activity } = await params;
  return trialsFile().find(({ code }) => code === decodeURIComponent(activity))!;
};

export async function generateMetadata(props: Props): Promise<Metadata> {
  return { title: (await find(props)).label };
}

export default async function Page(props: Props) {
  const { label, status, saving, samples } = await find(props);
  const shared = { id: "data.exposure.activity_saving", unit: "fraction", view: "scenario" } as const;
  return (
    <>
      <LoadSite />
      <MadeUp placeholder={siteFile().placeholder} />
      <p className="text-sm"><Link className="link" href="/trials">All kinds of work</Link></p>
      <h1 className="mt-2">{label}</h1>
      <p className="mt-3 text-lg">
        Time saved: <Num {...shared} value={saving[1]} />, likely <Num {...shared} value={saving[0]} figures={2} /> to <Num {...shared} value={saving[2]} figures={2} />.
      </p>
      <p className="text-ink-2">{STATUS[status]}.</p>
      <div className="mt-6 space-y-4">
        {samples.length === 0 && <p className="card">No trials have been run for this kind of work yet.</p>}
        {samples.map((sample) => (
          <article key={sample.id} className="card space-y-3">
            <h2>The task</h2>
            <p className="text-sm whitespace-pre-wrap">{sample.workOrder}</p>
            <details className="text-sm"><summary className="cursor-pointer">How it is graded</summary><p className="mt-2 whitespace-pre-wrap">{sample.guide}</p></details>
            {sample.attempts.map((made, place) => (
              <section key={place} className="rounded-lg border border-line p-3 text-sm">
                <h3>{made.system}</h3>
                <details className="mt-2"><summary className="cursor-pointer">What it made</summary><p className="mt-2 max-h-96 overflow-y-auto whitespace-pre-wrap">{made.output}</p></details>
                <ul className="mt-2 space-y-1">
                  {made.grades.map((grade, i) => (
                    <li key={i}>
                      {grade.grader_kind}: {grade.rating}. Checking took <Num {...shared} value={grade.check_minutes} unit={null} /> minutes and fixing <Num {...shared} value={grade.fix_minutes} unit={null} />.
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </article>
        ))}
      </div>
    </>
  );
}
