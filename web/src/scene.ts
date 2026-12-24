import type { Diff, Instance, Pose } from "./api";
import { type Look, type Side, isUnchanged, lookFor } from "./colors";
import { transformPoint } from "./pose";

/** One part to draw: an instance of A or B with its look. */
export interface SceneItem {
  key: string; // "before:<id>" or "after:<id>", unique in one diff
  side: Side;
  id: number;
  partRef: string;
  pose: Pose;
  look: Look;
  label: string | null;
}

export const itemKey = (side: Side, id: number) => `${side}:${id}`;

/**
 * Everything to draw for a diff: B's leaves, and what A contributes (removed
 * parts and ghosts of moved ones). Subassemblies have no mesh and are not
 * drawn; their parts are. With showUnchanged off, B's unchanged and merely
 * renamed parts are left out.
 */
export function sceneItems(diff: Diff, showUnchanged: boolean): SceneItem[] {
  const renamedFrom = new Map<number, string>();
  for (const record of diff.records) {
    if (record.kind === "renamed" && record.after_ref !== null && !("subassembly" in record.detail)) {
      renamedFrom.set(record.after_ref, String(record.detail.before));
    }
  }
  const items: SceneItem[] = [];
  const add = (side: Side, instance: Instance) => {
    if (instance.part_ref === null) return;
    const look = lookFor(instance.kind, instance.changes, side);
    if (look === null) return;
    if (side === "after" && !showUnchanged && isUnchanged(instance.kind)) return;
    const was = renamedFrom.get(instance.id);
    const label = look.label ? (was === undefined ? instance.name : `${instance.name} (was ${was})`) : null;
    items.push({ key: itemKey(side, instance.id), side, id: instance.id, partRef: instance.part_ref, pose: instance.pose, look, label });
  };
  diff.before.forEach((instance) => add("before", instance));
  diff.after.forEach((instance) => add("after", instance));
  return items;
}

/**
 * The keys of the parts whose labels are shown: labels would cover parts and
 * each other if all were on, so a label shows only while its part is under
 * the pointer or highlighted (its changelog line hovered, or it was clicked).
 */
export function shownLabels(items: SceneItem[], highlighted: Set<string>, hovered: string | null): Set<string> {
  return new Set(
    items.filter((item) => item.label !== null && (item.key === hovered || highlighted.has(item.key))).map((item) => item.key),
  );
}

type Point = [number, number, number];

/** A line from where a moved part was (its ghost) to where it is now. */
export interface MotionLine {
  key: string; // the ghost's scene key
  from: Point;
  to: Point;
}

// Shorter than this (mm) is a turn in place: there is no line to draw.
const MIN_LINE_MM = 1e-6;

const origin = (pose: Pose): Point => [pose[0][3], pose[1][3], pose[2][3]];

/**
 * One line per ghost, from the part's centroid in A to its centroid in B (a
 * part's pose places its canonical frame, whose origin is the centroid).
 *
 * A part with its own moved record has its partner in B: the line ends at
 * that partner. A part moved only by its subassembly has no record of its
 * own (D4 roll-up); the nearest moved subassembly above it carries the
 * world motion its parts fit, so the line ends at that motion applied to
 * the part's centroid.
 */
export function motionLines(diff: Diff): MotionLine[] {
  const after = new Map(diff.after.map((i) => [i.id, i]));
  const before = new Map(diff.before.map((i) => [i.id, i]));
  const partner = new Map<number, number>();
  const subassemblyMotion = new Map<number, Pose>();
  for (const record of diff.records) {
    if (record.kind !== "moved" || record.before_ref === null || record.after_ref === null) continue;
    if ("subassembly" in record.detail) subassemblyMotion.set(record.before_ref, record.detail.motion as Pose);
    else partner.set(record.before_ref, record.after_ref);
  }

  const lines: MotionLine[] = [];
  for (const instance of diff.before) {
    if (instance.part_ref === null || !instance.changes.includes("moved")) continue;
    const from = origin(instance.pose);
    let to: Point | null = null;
    const own = partner.get(instance.id);
    if (own !== undefined && after.has(own)) {
      to = origin(after.get(own)!.pose);
    } else {
      for (let up = instance.parent; up !== null && to === null; up = before.get(up)?.parent ?? null) {
        const motion = subassemblyMotion.get(up);
        if (motion !== undefined) to = transformPoint(motion, from);
      }
    }
    if (to === null || Math.hypot(to[0] - from[0], to[1] - from[1], to[2] - from[2]) < MIN_LINE_MM) continue;
    lines.push({ key: itemKey("before", instance.id), from, to });
  }
  return lines;
}
