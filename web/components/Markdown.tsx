/** The little of Markdown that the reasoning notes use, without letting any HTML through. */

import type { ReactNode } from "react";

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/).map((part, place) => {
    if (part.startsWith("**")) return <strong key={place}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("`")) return <code key={place}>{part.slice(1, -1)}</code>;
    const link = /^\[([^\]]+)\]/.exec(part);
    return link ? link[1] : part;
  });
}

function row(line: string): string[] {
  return line.split("|").slice(1, -1).map((cell) => cell.trim());
}

export function Markdown({ text }: { text: string }) {
  return (
    <div className="space-y-3 text-sm">
      {text
        .trim()
        .split(/\n{2,}/)
        .map((block, place) => {
          const lines = block.split("\n");
          const title = /^(#+)\s+(.*)/.exec(block);
          if (title) return <h3 key={place}>{inline(title[2]!)}</h3>;
          if (/^\|/.test(block)) {
            const [head, , ...body] = lines;
            return (
              <div key={place} className="overflow-x-auto">
                <table className="data-table">
                  <thead>
                    <tr>{row(head!).map((cell, i) => <th key={i} scope="col">{inline(cell)}</th>)}</tr>
                  </thead>
                  <tbody>
                    {body.map((line, i) => (
                      <tr key={i}>{row(line).map((cell, j) => <td key={j}>{inline(cell)}</td>)}</tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          }
          if (/^\d+\. /.test(block) || /^- /.test(block)) {
            const items = block.split(/\n(?=\d+\. |- )/).map((one) => one.replace(/^(?:\d+\.|-) /, ""));
            const List = block.startsWith("-") ? "ul" : "ol";
            return (
              <List key={place} className={`space-y-1 pl-5 ${List === "ul" ? "list-disc" : "list-decimal"}`}>
                {items.map((one, i) => <li key={i}>{inline(one)}</li>)}
              </List>
            );
          }
          return <p key={place}>{inline(block)}</p>;
        })}
    </div>
  );
}
