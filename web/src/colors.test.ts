import { describe, expect, it } from "vitest";
import { GHOST_OPACITY, KIND_COLORS, REMOVED_OPACITY, isUnchanged, lookFor } from "./colors";

describe("lookFor", () => {
  it("draws every B instance solid in its kind's color", () => {
    expect(lookFor("added", ["added"], "after")).toEqual({ color: KIND_COLORS.added, opacity: 1, label: false });
    expect(lookFor("geometry_changed", ["geometry_changed"], "after")?.color).toBe(KIND_COLORS.geometry_changed);
    expect(lookFor("material_changed", ["material_changed"], "after")?.color).toBe(KIND_COLORS.material_changed);
    expect(lookFor("ambiguous", ["ambiguous"], "after")?.color).toBe(KIND_COLORS.ambiguous);
    expect(lookFor("moved", ["moved"], "after")).toEqual({ color: KIND_COLORS.moved, opacity: 1, label: false });
  });

  it("keeps a renamed part grey and labels it", () => {
    expect(lookFor("renamed", ["renamed"], "after")).toEqual({ color: KIND_COLORS.unchanged, opacity: 1, label: true });
    // Moved and renamed: blue, still labelled.
    expect(lookFor("moved", ["moved", "renamed"], "after")?.label).toBe(true);
  });

  it("draws a removed part from A in semi-transparent red", () => {
    expect(lookFor("removed", ["removed"], "before")).toEqual({
      color: KIND_COLORS.removed,
      opacity: REMOVED_OPACITY,
      label: false,
    });
  });

  it("leaves a faint ghost where a moved part was, even if it was also reshaped", () => {
    const ghost = { color: KIND_COLORS.moved, opacity: GHOST_OPACITY, label: false };
    expect(lookFor("moved", ["moved"], "before")).toEqual(ghost);
    expect(lookFor("geometry_changed", ["geometry_changed", "moved"], "before")).toEqual(ghost);
  });

  it("draws nothing else from A", () => {
    for (const kind of ["unchanged", "renamed", "geometry_changed", "material_changed", "ambiguous"] as const) {
      expect(lookFor(kind, [kind], "before")).toBeNull();
    }
  });

  it("uses distinct colors for the kinds that are colored", () => {
    const colored = ["added", "removed", "moved", "geometry_changed", "material_changed", "ambiguous", "unchanged"] as const;
    expect(new Set(colored.map((k) => KIND_COLORS[k])).size).toBe(colored.length);
  });
});

describe("isUnchanged", () => {
  it("counts a rename as unchanged in 3D", () => {
    expect(isUnchanged("unchanged")).toBe(true);
    expect(isUnchanged("renamed")).toBe(true);
    expect(isUnchanged("moved")).toBe(false);
  });
});
