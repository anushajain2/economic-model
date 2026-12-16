import type { Metadata } from "next";
import { JobCard } from "@/components/JobCard";

export const metadata: Metadata = { title: "Your job" };

export default function Page() {
  return <JobCard />;
}
