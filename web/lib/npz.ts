/** Read the engine's `values.npz`: a zip of NumPy arrays. */

import { unzipSync } from "fflate";

export interface Values {
  shape: number[];
  data: Float32Array | Float64Array;
}

export class FormatError extends Error {}

const READERS: Record<string, (buffer: ArrayBuffer) => Float32Array | Float64Array> = {
  "<f4": (buffer) => new Float32Array(buffer),
  "<f8": (buffer) => new Float64Array(buffer),
};

export function readNpy(file: Uint8Array): Values {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  if (file.length < 10 || file[0] !== 0x93 || String.fromCharCode(...file.subarray(1, 6)) !== "NUMPY") {
    throw new FormatError("this isn't a NumPy array");
  }
  const long = file[6]! > 1;
  const start = long ? 12 : 10;
  const size = long ? view.getUint32(8, true) : view.getUint16(8, true);
  const header = new TextDecoder().decode(file.subarray(start, start + size));
  const type = /'descr':\s*'([^']+)'/.exec(header)?.[1] ?? "";
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? "";
  const read = READERS[type];
  if (read === undefined || /'fortran_order':\s*True/.test(header)) {
    throw new FormatError(`arrays of type ${type || "unknown"} aren't supported`);
  }
  // Copied, because the numbers may not start at a multiple of their size.
  const data = read(file.slice(start + size).buffer);
  return { data, shape: shape.split(",").flatMap((one) => (one.trim() ? [Number(one)] : [])) };
}

/** Every array by name. `about`, which holds text, is left out. */
export function readNpz(content: Uint8Array): Map<string, Values> {
  const files = unzipSync(content, { filter: (file) => file.name !== "about.npy" });
  return new Map(
    Object.entries(files).map(([name, file]) => [name.replace(/\.npy$/, ""), readNpy(file)]),
  );
}
