import type { Branches, Commit } from "./api";

/** A commit's place in the drawn graph: one row per commit, one column per lane. */
export interface GraphNode {
  commit: Commit;
  row: number;
  col: number;
}

/**
 * One child-to-parent link, as points (col, row) to join with straight lines:
 * out of the child into the lane that held the parent, down that lane, and
 * into the parent.
 */
export interface GraphEdge {
  from: string;
  to: string;
  points: [number, number][];
}

export interface GraphLayout {
  nodes: GraphNode[];
  edges: GraphEdge[];
  width: number; // lanes used
}

/**
 * Lay out commits given children first (the /api/log order) as a DAG drawn top down.
 *
 * Lanes are columns that wait for a commit. A commit takes the leftmost lane
 * waiting for it (or the leftmost free lane, for a branch tip), and hands
 * that lane on to its first parent, so a first-parent line stays in one
 * column. Further parents of a merge reuse a lane already waiting for them
 * or open the leftmost free one. When several lanes wait for the same
 * commit (two branches from one point), it takes the leftmost and the
 * others end there.
 */
export function layoutGraph(commits: Commit[]): GraphLayout {
  const lanes: (string | null)[] = [];
  const rowOf = new Map<string, number>();
  const colOf = new Map<string, number>();
  // The lane each edge waits in, keyed "child parent".
  const edgeLane = new Map<string, number>();
  const freeLane = () => {
    const i = lanes.indexOf(null);
    return i === -1 ? lanes.length : i;
  };

  commits.forEach((commit, row) => {
    let col = lanes.indexOf(commit.id);
    if (col === -1) col = freeLane();
    lanes.forEach((waiting, i) => {
      if (waiting === commit.id) lanes[i] = null;
    });
    lanes[col] = null;
    rowOf.set(commit.id, row);
    colOf.set(commit.id, col);

    commit.parents.forEach((parent, i) => {
      let lane: number;
      if (i === 0) {
        lane = col;
      } else {
        lane = lanes.indexOf(parent);
        if (lane === -1) lane = freeLane();
      }
      lanes[lane] = parent;
      edgeLane.set(`${commit.id} ${parent}`, lane);
    });
    while (lanes.length > 0 && lanes[lanes.length - 1] === null) lanes.pop();
  });

  const nodes = commits.map((commit) => ({ commit, row: rowOf.get(commit.id)!, col: colOf.get(commit.id)! }));
  const edges: GraphEdge[] = [];
  for (const commit of commits) {
    for (const parent of commit.parents) {
      if (!rowOf.has(parent)) continue; // not in the log; nothing to draw to
      const [r1, c1] = [rowOf.get(commit.id)!, colOf.get(commit.id)!];
      const [r2, c2] = [rowOf.get(parent)!, colOf.get(parent)!];
      const lane = edgeLane.get(`${commit.id} ${parent}`)!;
      const points: [number, number][] =
        r2 - r1 <= 1
          ? [
              [c1, r1],
              [c2, r2],
            ]
          : [
              [c1, r1],
              [lane, r1 + 1],
              [lane, r2 - 1],
              [c2, r2],
            ];
      edges.push({ from: commit.id, to: parent, points: dedupe(points) });
    }
  }
  const width = Math.max(0, ...nodes.map((n) => n.col + 1), ...edges.flatMap((e) => e.points.map(([c]) => c + 1)));
  return { nodes, edges, width };
}

function dedupe(points: [number, number][]): [number, number][] {
  return points.filter((p, i) => i === 0 || p[0] !== points[i - 1][0] || p[1] !== points[i - 1][1]);
}

/** The pair shown when the viewer opens: B the current branch's tip, A its first parent (B itself for a root). */
export function defaultPair(commits: Commit[], branches: Branches): { a: string; b: string } | null {
  const tip = branches.branches.find((branch) => branch.name === branches.current)?.commit;
  const b = commits.find((commit) => commit.id === tip) ?? commits[0];
  if (b === undefined) return null;
  return { a: b.parents[0] ?? b.id, b: b.id };
}

/** Two clicked commits as (A, B): the one further down the log, the older side, is A. */
export function orderPair(commits: Commit[], x: string, y: string): { a: string; b: string } {
  const index = (id: string) => commits.findIndex((commit) => commit.id === id);
  return index(x) >= index(y) ? { a: x, b: y } : { a: y, b: x };
}
