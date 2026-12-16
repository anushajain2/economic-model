/** Pictures to share, drawn in the browser. Nothing is uploaded. */

const WIDTH = 1200;
const HEIGHT = 630;
const SIDE = 64;
const FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';

export interface Picture {
  title: string;
  rows: { label: string; value: string; range?: string }[];
  settings: string[];
  note: string;
}

/** Break text into lines that fit. */
export function wrap(text: string, fits: (line: string) => boolean): string[] {
  const lines: string[] = [];
  for (const word of text.split(" ")) {
    const last = lines.at(-1);
    if (last !== undefined && fits(`${last} ${word}`)) lines[lines.length - 1] = `${last} ${word}`;
    else lines.push(word);
  }
  return lines;
}

export async function draw({ title, rows, settings, note }: Picture): Promise<Blob> {
  const canvas = document.createElement("canvas");
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  const pen = canvas.getContext("2d")!;
  const write = (text: string, x: number, y: number, size: number, weight = 400, color = "#191919") => {
    pen.font = `${weight} ${size}px ${FONT}`;
    pen.fillStyle = color;
    pen.fillText(text, x, y);
  };
  const lines = (text: string, size: number, weight: number, width: number) => {
    pen.font = `${weight} ${size}px ${FONT}`;
    return wrap(text, (line) => pen.measureText(line).width <= width);
  };
  pen.fillStyle = "#ffffff";
  pen.fillRect(0, 0, WIDTH, HEIGHT);
  write("Ripple", SIDE, 76, 26, 600, "#5c5c5c");
  let y = 130;
  for (const line of lines(title, 44, 650, WIDTH - 2 * SIDE).slice(0, 2)) {
    write(line, SIDE, y, 44, 650);
    y += 52;
  }
  y += 18;
  const column = (WIDTH - 2 * SIDE) / 3;
  rows.slice(0, 6).forEach((row, place) => {
    const x = SIDE + (place % 3) * column;
    const top = y + Math.floor(place / 3) * 140;
    lines(row.label, 20, 400, column - 24).slice(0, 2).forEach((line, i) => write(line, x, top + i * 24, 20, 400, "#5c5c5c"));
    write(row.value, x, top + 80, 34, 650);
    if (row.range) write(row.range, x, top + 108, 19);
  });
  const foot = lines(settings.join(" · "), 19, 400, WIDTH - 2 * SIDE).slice(0, 2);
  foot.forEach((line, i) => write(line, SIDE, HEIGHT - 92 + i * 26 - (foot.length - 1) * 26, 19, 400, "#5c5c5c"));
  write(note, SIDE, HEIGHT - 44, 19, 600);
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("the picture can't be made"))), "image/png"),
  );
}

/** Offer the picture to other apps on a phone, or save it. */
export async function share(picture: Blob, name: string): Promise<void> {
  const file = new File([picture], `${name}.png`, { type: "image/png" });
  if (matchMedia("(pointer: coarse)").matches && navigator.canShare?.({ files: [file] })) {
    await navigator.share({ files: [file] }).catch(() => undefined);
    return;
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(picture);
  link.download = file.name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}
