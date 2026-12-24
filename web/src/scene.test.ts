import { describe, expect, it } from "vitest";
import type { Diff, Instance, Kind } from "./api";
import { GHOST_OPACITY, KIND_COLORS, REMOVED_OPACITY } from "./colors";
import { motionLines, sceneItems, shownLabels } from "./scene";

const I = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];

function instance(id: number, name: string, kind: Kind, changes: string[] = kind === "unchanged" ? [] : [kind]): Instance {
  return { id, name, parent: 0, part_ref: `p${name}`, material: null, pose: I, kind, changes };
}

const root = (id: number): Instance => ({ ...instance(id, "rig", "unchanged"), parent: null, part_ref: null });

// The demo pair: washer swapped for a nut, bolt moved and renamed, plate untouched.
const DIFF: Diff = {
  a: "a",
  b: "b",
  records: [
    { kind: "removed", before_ref: 1, after_ref: null, detail: { name: "washer" } },
    { kind: "added", before_ref: null, after_ref: 1, detail: { name: "nut" } },
    { kind: "moved", before_ref: 2, after_ref: 2, detail: {} },
    { kind: "renamed", before_ref: 2, after_ref: 2, detail: { before: "bolt", after: "bolt_m5" } },
  ],
  before: [root(0), instance(1, "washer", "removed"), instance(2, "bolt", "moved", ["moved", "renamed"]), instance(3, "plate", "unchanged")],
  after: [root(0), instance(1, "nut", "added"), instance(2, "bolt_m5", "moved", ["moved", "renamed"]), instance(3, "plate", "unchanged")],
  changelog: { summary: "", sections: [] },
};

describe("sceneItems", () => {
  it("draws B's parts, A's removed part and a ghost of the moved one, and no subassembly", () => {
    const items = sceneItems(DIFF, true);
    expect(items.map((i) => [i.key, i.look.color, i.look.opacity])).toEqual([
      ["before:1", KIND_COLORS.removed, REMOVED_OPACITY],
      ["before:2", KIND_COLORS.moved, GHOST_OPACITY],
      ["after:1", KIND_COLORS.added, 1],
      ["after:2", KIND_COLORS.moved, 1],
      ["after:3", KIND_COLORS.unchanged, 1],
    ]);
  });

  it("labels a renamed part with its old name", () => {
    const labels = Object.fromEntries(sceneItems(DIFF, true).map((i) => [i.key, i.label]));
    expect(labels["after:2"]).toBe("bolt_m5 (was bolt)");
    expect(labels["after:3"]).toBeNull();
    expect(labels["before:2"]).toBeNull();
  });

  it("hides unchanged and merely renamed parts when asked", () => {
    const renamedOnly = { ...DIFF, after: [...DIFF.after, instance(4, "base_block", "renamed")] };
    const keys = sceneItems(renamedOnly, false).map((i) => i.key);
    expect(keys).toEqual(["before:1", "before:2", "after:1", "after:2"]);
  });
});

describe("shownLabels", () => {
  const items = sceneItems(DIFF, true);

  it("shows no label until something is hovered", () => {
    expect(shownLabels(items, new Set(), null)).toEqual(new Set());
  });

  it("shows a renamed part's label while it is under the pointer", () => {
    expect(shownLabels(items, new Set(), "after:2")).toEqual(new Set(["after:2"]));
  });

  it("shows it while its changelog line is hovered", () => {
    // The renamed line names the part on both sides; only B's has a label.
    expect(shownLabels(items, new Set(["before:2", "after:2"]), null)).toEqual(new Set(["after:2"]));
  });

  it("never shows a label for a part that has none", () => {
    expect(shownLabels(items, new Set(["after:1", "after:3"]), "after:3")).toEqual(new Set());
  });
});

const at = (x: number, y: number, z: number) => [
  [1, 0, 0, x],
  [0, 1, 0, y],
  [0, 0, 1, z],
  [0, 0, 0, 1],
];

describe("motionLines", () => {
  it("joins a moved part's centroid in A to its partner's in B", () => {
    const diff: Diff = {
      ...DIFF,
      before: DIFF.before.map((i) => (i.id === 2 ? { ...i, pose: at(10, 0, 0) } : i)),
      after: DIFF.after.map((i) => (i.id === 2 ? { ...i, pose: at(15, 0, 0) } : i)),
    };
    expect(motionLines(diff)).toEqual([{ key: "before:2", from: [10, 0, 0], to: [15, 0, 0] }]);
  });

  it("moves a part without a record of its own by its subassembly's motion", () => {
    // mount (1) holds bracket (2) and motor (3); the mount moved 12 mm +Y.
    const leaf = (id: number, name: string, x: number): Instance => ({
      ...instance(id, name, "moved"),
      parent: 1,
      pose: at(x, 0, 0),
    });
    const mount: Instance = { ...instance(1, "mount", "moved"), part_ref: null };
    const diff: Diff = {
      ...DIFF,
      records: [{ kind: "moved", before_ref: 1, after_ref: 1, detail: { motion: at(0, 12, 0), subassembly: {} } }],
      before: [root(0), mount, leaf(2, "bracket", 5), leaf(3, "motor", -5)],
      after: [root(0), mount, leaf(2, "bracket", 5), leaf(3, "motor", -5)],
    };
    expect(motionLines(diff)).toEqual([
      { key: "before:2", from: [5, 0, 0], to: [5, 12, 0] },
      { key: "before:3", from: [-5, 0, 0], to: [-5, 12, 0] },
    ]);
  });

  it("prefers a part's own move inside a moved subassembly", () => {
    const mount: Instance = { ...instance(1, "mount", "moved"), part_ref: null };
    const bracket: Instance = { ...instance(2, "bracket", "moved"), parent: 1, pose: at(5, 0, 0) };
    const diff: Diff = {
      ...DIFF,
      records: [
        { kind: "moved", before_ref: 1, after_ref: 1, detail: { motion: at(0, 12, 0), subassembly: {} } },
        { kind: "moved", before_ref: 2, after_ref: 2, detail: {} },
      ],
      before: [root(0), mount, bracket],
      after: [root(0), mount, { ...bracket, pose: at(8, 12, 0) }],
    };
    expect(motionLines(diff)).toEqual([{ key: "before:2", from: [5, 0, 0], to: [8, 12, 0] }]);
  });

  it("draws no line for a turn in place or a part that did not move", () => {
    // The fixture's bolt has the same pose on both sides: rotated, not moved.
    expect(motionLines(DIFF)).toEqual([]);
  });
});
