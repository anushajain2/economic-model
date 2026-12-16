import { describe, expect, it } from "vitest";
import { axis, format, formatNumber, period, quarterLabel } from "@/lib/format";

describe("numbers", () => {
  it.each([
    [1234567, 3, "1.23 million"],
    [999999, 3, "1 million"],
    [7_700_000_000, 2, "7.7 billion"],
    [-102.4, 3, "−102"],
    [0, 3, "0"],
    [0.01604, 3, "0.016"],
    [2516.7, 3, "2,520"],
  ])("writes %d with %d figures as %s", (value, figures, text) => {
    expect(formatNumber(value, figures)).toBe(text);
  });

  it.each([
    [-205.1, "dollars per quarter", { change: true }, "−$205"],
    [1212518, "dollars per quarter", { change: true }, "+$1.21 million"],
    [0.0349, "fraction", {}, "3.49%"],
    [0.0189, "fraction", { change: true }, "+1.89 points"],
    [-0.05, "index, base year = 1", { change: true }, "−5%"],
    [-0.05, "fraction", { change: true, unsigned: true }, "5 points"],
    [26, "weeks", {}, "26 weeks"],
  ])("writes %d %s", (value, unit, style, text) => {
    expect(format(value, unit, style)).toBe(text);
  });

  it("names the time that money is counted over", () => {
    expect(period("dollars per quarter")).toBe("a quarter");
    expect(period("fraction")).toBe("");
  });
});

it("keeps axes short", () => {
  expect(axis(1_200_000, "dollars per quarter")).toBe("$1.2M");
  expect(axis(-0.4, "fraction")).toBe("−40%");
});

it("counts calendar quarters", () => {
  expect(quarterLabel("2027Q1", 0)).toBe("Q1 2027");
  expect(quarterLabel("2027Q1", 3)).toBe("Q4 2027");
  expect(quarterLabel("2027Q3", 2)).toBe("Q1 2028");
  expect(quarterLabel("nonsense", 2)).toBe("");
});
