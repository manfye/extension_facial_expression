import { describe, expect, it } from "vitest";
import { emojiForExpression } from "../src/lib/emoji";

describe("emojiForExpression", () => {
  it("maps known labels", () => {
    expect(emojiForExpression("happy")).toBeTruthy();
    expect(emojiForExpression("neutral")).toBeTruthy();
    expect(emojiForExpression("angry")).toBeTruthy();
  });
  it("falls back for unknown", () => {
    expect(emojiForExpression("unknown")).toBeTruthy();
    expect(emojiForExpression("uncertain")).toBeTruthy();
  });
  it("is stable", () => {
    expect(emojiForExpression("happy")).toBe(emojiForExpression("happy"));
  });
});
