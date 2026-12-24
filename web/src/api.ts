// Shapes of the read-only API that `diffforge serve` offers (docs/SPEC.md,
// Phase 2 parts C1 and C2), and plain fetchers for them.

export type Kind =
  | "added"
  | "removed"
  | "moved"
  | "geometry_changed"
  | "material_changed"
  | "renamed"
  | "ambiguous"
  | "unchanged";

/** A 4x4 matrix in mm, as the API sends it: a list of rows. */
export type Pose = number[][];

export interface Commit {
  id: string;
  tree: string;
  parents: string[];
  author: string;
  timestamp: string;
  message: string;
  branches: string[];
}

export interface Branches {
  current: string;
  branches: { name: string; commit: string }[];
}

export interface Instance {
  id: number;
  name: string;
  parent: number | null;
  part_ref: string | null;
  material: string | null;
  pose: Pose;
  kind: Kind;
  changes: string[];
}

export interface ChangeRecord {
  kind: string;
  before_ref: number | null;
  after_ref: number | null;
  detail: Record<string, unknown>;
}

export interface ChangelogLine {
  text: string;
  before: number[];
  after: number[];
}

export interface ChangelogSection {
  kind: string;
  heading: string;
  lines: ChangelogLine[];
}

export interface Diff {
  a: string;
  b: string;
  records: ChangeRecord[];
  before: Instance[];
  after: Instance[];
  changelog: { summary: string; sections: ChangelogSection[] };
}

export interface Mesh {
  part_ref: string;
  frame: "canonical";
  vertices: number[];
  normals: number[];
  indices: number[];
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `${url}: HTTP ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export const fetchBranches = () => getJson<Branches>("/api/branches");
export const fetchLog = () => getJson<{ commits: Commit[] }>("/api/log").then((body) => body.commits);
export const fetchDiff = (a: string, b: string) =>
  getJson<Diff>(`/api/diff?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
export const fetchMesh = (partRef: string) => getJson<Mesh>(`/api/parts/${partRef}/mesh`);
