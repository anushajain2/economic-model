/** Pictures to share, drawn in the browser. Nothing is uploaded. */

import { HEIGHT, layout, WIDTH, type Picture } from "./picture";

const FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';

export async function draw(picture: Picture): Promise<Blob> {
  const canvas = document.createElement("canvas");
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  const pen = canvas.getContext("2d")!;
  const font = (size: number, bold: boolean) => `${bold ? 650 : 400} ${size}px ${FONT}`;
  const pieces = layout(picture, (text, size, bold) => {
    pen.font = font(size, bold);
    return pen.measureText(text).width;
  });
  pen.fillStyle = "#ffffff";
  pen.fillRect(0, 0, WIDTH, HEIGHT);
  for (const { text, x, y, size, bold, soft } of pieces) {
    pen.font = font(size, bold);
    pen.fillStyle = soft ? "#5c5c5c" : "#191919";
    pen.fillText(text, x, y);
  }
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
