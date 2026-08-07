import { describe, expect, it } from "vitest";
import { colorForId } from "../src/lib/color";

describe("colorForId", () => {
  it("is deterministic per id", () => {
    expect(colorForId(1)).toBe(colorForId(1));
    expect(colorForId(2)).toBe(colorForId(2));
  });
  it("gives distinct colors for distinct ids", () => {
    const c1 = colorForId(1);
    const c2 = colorForId(2);
    const c3 = colorForId(3);
    expect(c1).not.toBe(c2);
    expect(c2).not.toBe(c3);
    expect(c1).not.toBe(c3);
  });
  it("returns hsl string", () => {
    expect(colorForId(42)).toMatch(/^hsl\(/);
  });
});
