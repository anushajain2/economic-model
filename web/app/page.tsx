import { Landing } from "@/components/Landing";
import { presetFile, siteFile } from "@/lib/files";

export default function Page() {
  const { presets } = siteFile();
  const listed = presets.map(({ name, label, question, token }) => ({ name, label, question, token }));
  return <Landing first={presetFile(presets[0]!.name)} presets={listed} />;
}
