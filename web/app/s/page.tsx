import type { Metadata } from "next";
import { Workspace } from "@/components/Workspace";

export const metadata: Metadata = { title: "Change the scenario" };

export default function Page() {
  return <Workspace />;
}
