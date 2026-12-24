import { describe, expect, it } from "vitest";
import type { Diff } from "./api";
import { lineId, lineKeys, linesForKey } from "./links";

const CHANGELOG: Diff["changelog"] = {
  summary: "4 parts before, 4 after: 1 unchanged, 1 removed, 1 added, 1 moved, 1 renamed",
  sections: [
    { kind: "removed", heading: "Removed", lines: [{ text: "washer: removed", before: [1], after: [] }] },
    { kind: "added", heading: "Added", lines: [{ text: "nut: added", before: [], after: [1] }] },
    { kind: "moved", heading: "Moved", lines: [{ text: "bolt_m5: moved 5.0 mm +X", before: [2], after: [2] }] },
    { kind: "renamed", heading: "Renamed", lines: [{ text: "bolt_m5: renamed from bolt", before: [2], after: [2] }] },
  ],
};

describe("lineKeys", () => {
  it("names the line's parts on each side", () => {
    expect(lineKeys(CHANGELOG, lineId(0, 0))).toEqual(new Set(["before:1"]));
    expect(lineKeys(CHANGELOG, lineId(2, 0))).toEqual(new Set(["before:2", "after:2"]));
  });

  it("keeps the same instance id apart on the two sides", () => {
    // Instance 1 is the washer in A and the nut in B.
    expect(lineKeys(CHANGELOG, lineId(1, 0)).has("before:1")).toBe(false);
  });

  it("is empty for a line that does not exist", () => {
    expect(lineKeys(CHANGELOG, lineId(9, 0)).size).toBe(0);
  });
});

describe("linesForKey", () => {
  it("finds every line about a part, in order", () => {
    expect(linesForKey(CHANGELOG, "after:2")).toEqual([lineId(2, 0), lineId(3, 0)]);
    expect(linesForKey(CHANGELOG, "before:2")).toEqual([lineId(2, 0), lineId(3, 0)]);
    expect(linesForKey(CHANGELOG, "before:1")).toEqual([lineId(0, 0)]);
  });

  it("finds nothing for an unchanged part", () => {
    expect(linesForKey(CHANGELOG, "after:3")).toEqual([]);
  });
});
