import type { Diff, Instance, Pose } from "./api";
import { type Look, type Side, isUnchanged, lookFor } from "./colors";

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
