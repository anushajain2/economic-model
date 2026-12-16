/** The picture for a link, as SVG. */

import { HEIGHT, layout, WIDTH, type Measure, type Picture } from "../../../web/lib/picture";

const ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export const escape = (text: string) => text.replace(/[&<>"']/g, (one) => ESCAPES[one]!);

export const text = (content: string, x: number, y: number, size: number, bold: boolean, color = "#191919") =>
  `<text x="${x}" y="${y}" font-family="Inter" font-size="${size}" font-weight="${bold ? 600 : 400}" fill="${color}">${escape(content)}</text>`;

export function draw(picture: Picture, measure: Measure): string {
  const parts = layout(picture, measure).map((one) => text(one.text, one.x, one.y, one.size, one.bold, one.soft ? "#5c5c5c" : undefined));
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${HEIGHT}"><rect width="100%" height="100%" fill="#ffffff"/>${parts.join("")}</svg>`;
}
