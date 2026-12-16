import { expect, it } from "vitest";
import { wrap } from "@/lib/image";

it("breaks lines between words", () => {
  expect(wrap("one two three four", (line) => line.length <= 9)).toEqual(["one two", "three", "four"]);
});
