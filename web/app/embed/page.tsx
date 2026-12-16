import type { Metadata } from "next";
import { Embed } from "@/components/Embed";

export const metadata: Metadata = { title: "Embedded results" };

export default function Page() {
  return <Embed />;
}
