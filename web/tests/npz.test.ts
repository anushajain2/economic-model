import { zipSync } from "fflate";
import { expect, it } from "vitest";
import { readNpz } from "@/lib/npz";

function npy(type: string, shape: string, data: Uint8Array): Uint8Array {
  const text = `{'descr': '${type}', 'fortran_order': False, 'shape': ${shape}, }`;
  const header = new TextEncoder().encode(text.padEnd(117, " ") + "\n");
  const start = new Uint8Array([0x93, ...new TextEncoder().encode("NUMPY"), 1, 0, header.length, 0]);
  return new Uint8Array([...start, ...header, ...data]);
}

it("reads NumPy files", () => {
  const data = new Uint8Array(new Float32Array([1.5, -2, 3, 4, 5, 6]).buffer);
  const found = readNpz(zipSync({ "diff/a.npy": npy("<f4", "(2, 3)", data) })).get("diff/a")!;
  expect(found.shape).toEqual([2, 3]);
  expect([...found.data]).toEqual([1.5, -2, 3, 4, 5, 6]);
});
