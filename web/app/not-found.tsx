import Link from "next/link";

export default function NotFound() {
  return (
    <section className="card">
      <h1>This page doesn&apos;t exist</h1>
      <p className="mt-3"><Link className="link" href="/">Go to the front page</Link></p>
    </section>
  );
}
