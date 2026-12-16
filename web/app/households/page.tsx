import type { Metadata } from "next";
import { Households } from "@/components/Households";

export const metadata: Metadata = { title: "Households like yours" };

export default function Page() {
  return <Households />;
}
