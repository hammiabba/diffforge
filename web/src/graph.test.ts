import { describe, expect, it } from "vitest";
import type { Branches, Commit } from "./api";
import { defaultPair, layoutGraph, orderPair } from "./graph";

function commit(id: string, parents: string[] = [], branches: string[] = []): Commit {
  return { id, tree: `t${id}`, parents, author: "a", timestamp: "", message: id, branches };
}

const place = (commits: Commit[]) =>
  Object.fromEntries(layoutGraph(commits).nodes.map((n) => [n.commit.id, [n.row, n.col]]));

describe("layoutGraph", () => {
  it("draws a linear history in one column", () => {
    const log = [commit("c", ["b"]), commit("b", ["a"]), commit("a")];
    const layout = layoutGraph(log);
    expect(place(log)).toEqual({ c: [0, 0], b: [1, 0], a: [2, 0] });
    expect(layout.width).toBe(1);
    expect(layout.edges.map((e) => e.points)).toEqual([
      [
        [0, 0],
        [0, 1],
      ],
      [
        [0, 1],
        [0, 2],
      ],
    ]);
  });

  it("puts a second branch in its own lane down to the fork", () => {
    // main: base - m1 - m2, variant: base - v1
    const log = [commit("m2", ["m1"], ["main"]), commit("v1", ["base"], ["variant"]), commit("m1", ["base"]), commit("base")];
    const layout = layoutGraph(log);
    expect(place(log)).toEqual({ m2: [0, 0], v1: [1, 1], m1: [2, 0], base: [3, 0] });
    expect(layout.width).toBe(2);
    const v1 = layout.edges.find((e) => e.from === "v1")!;
    // Down its own lane, then into base.
    expect(v1.points).toEqual([
      [1, 1],
      [1, 2],
      [0, 3],
    ]);
  });

  it("joins a merge's second parent from its lane", () => {
    // merge of main (m1) and theirs (t1), both from base
    const log = [commit("merge", ["m1", "t1"], ["main"]), commit("t1", ["base"], ["theirs"]), commit("m1", ["base"]), commit("base")];
    const layout = layoutGraph(log);
    expect(place(log)).toEqual({ merge: [0, 0], t1: [1, 1], m1: [2, 0], base: [3, 0] });
    const toTheirs = layout.edges.find((e) => e.from === "merge" && e.to === "t1")!;
    expect(toTheirs.points).toEqual([
      [0, 0],
      [1, 1],
    ]);
    const toOurs = layout.edges.find((e) => e.from === "merge" && e.to === "m1")!;
    expect(toOurs.points).toEqual([
      [0, 0],
      [0, 1],
      [0, 2],
    ]);
    expect(layout.width).toBe(2);
  });

  it("never puts two commits in one lane while an edge waits in it", () => {
    const log = [
      commit("x2", ["x1"], ["x"]),
      commit("y2", ["y1"], ["y"]),
      commit("x1", ["base"]),
      commit("y1", ["base"]),
      commit("base"),
    ];
    const layout = layoutGraph(log);
    for (const edge of layout.edges) {
      const [, startRow] = edge.points[0];
      const [, endRow] = edge.points[edge.points.length - 1];
      for (const node of layout.nodes) {
        if (node.row <= startRow || node.row >= endRow) continue;
        // A node strictly between an edge's ends is never on the edge's lane segment.
        const lane = edge.points.find(([, r]) => r === node.row)?.[0];
        if (lane !== undefined && edge.points.length > 2) expect(node.col).not.toBe(lane);
      }
    }
    expect(place(log)).toEqual({ x2: [0, 0], y2: [1, 1], x1: [2, 0], y1: [3, 1], base: [4, 0] });
  });

  it("is empty for an empty log", () => {
    expect(layoutGraph([])).toEqual({ nodes: [], edges: [], width: 0 });
  });
});

describe("defaultPair", () => {
  const log = [commit("m2", ["m1"], ["main"]), commit("v1", ["m1"], ["variant"]), commit("m1")];
  const branches = (current: string): Branches => ({
    current,
    branches: [
      { name: "main", commit: "m2" },
      { name: "variant", commit: "v1" },
    ],
  });

  it("compares the current branch's tip with its first parent", () => {
    expect(defaultPair(log, branches("main"))).toEqual({ a: "m1", b: "m2" });
    expect(defaultPair(log, branches("variant"))).toEqual({ a: "m1", b: "v1" });
  });

  it("compares a root commit with itself", () => {
    const root = [commit("r", [], ["main"])];
    expect(defaultPair(root, { current: "main", branches: [{ name: "main", commit: "r" }] })).toEqual({ a: "r", b: "r" });
  });

  it("has nothing to show for an empty repository", () => {
    expect(defaultPair([], { current: "main", branches: [] })).toBeNull();
  });
});

describe("orderPair", () => {
  const log = [commit("c", ["b"]), commit("b", ["a"]), commit("a")];

  it("makes the older commit A whichever is clicked first", () => {
    expect(orderPair(log, "a", "c")).toEqual({ a: "a", b: "c" });
    expect(orderPair(log, "c", "a")).toEqual({ a: "a", b: "c" });
  });
});
