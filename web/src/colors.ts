import type { Kind } from "./api";

export type Side = "before" | "after";

/** How one instance of one side is drawn, or null when that side does not draw it. */
export interface Look {
  color: string;
  opacity: number;
  label: boolean; // show the instance's name next to it
}

export const KIND_COLORS: Record<Kind, string> = {
  added: "#2fa84f",
  removed: "#d64541",
  moved: "#2f7fd6",
  geometry_changed: "#e8c21c",
  material_changed: "#ef8a1f",
  renamed: "#c9ccd1", // the unchanged grey: a new name changes nothing in 3D
  ambiguous: "#8e4ec6",
  unchanged: "#c9ccd1",
};

export const REMOVED_OPACITY = 0.35;
export const GHOST_OPACITY = 0.15;

/**
 * The look of an instance, from its color kind and every record kind touching it.
 *
 * B is the model on screen, so every B instance is drawn solid in its kind's
 * color. From A only what is gone or has moved away is drawn: a removed part
 * semi-transparent red, and a faint blue ghost where a moved part used to be
 * (a part both moved and reshaped is colored as reshaped but still leaves a
 * ghost). A rename keeps the unchanged color and gets a label instead.
 */
export function lookFor(kind: Kind, changes: string[], side: Side): Look | null {
  if (side === "before") {
    if (kind === "removed") return { color: KIND_COLORS.removed, opacity: REMOVED_OPACITY, label: false };
    if (changes.includes("moved")) return { color: KIND_COLORS.moved, opacity: GHOST_OPACITY, label: false };
    return null;
  }
  return { color: KIND_COLORS[kind], opacity: 1, label: changes.includes("renamed") };
}

/** Whether an instance counts as unchanged for the "show unchanged" toggle. */
export function isUnchanged(kind: Kind): boolean {
  return kind === "unchanged" || kind === "renamed";
}

export const OUTLINE_OPACITY = 0.85;

/**
 * The edge outline drawn over a see-through part, or null for a solid one.
 *
 * A removed part or a ghost sits where other parts may cover it (a washer
 * under a plate). Its fill is translucent and depth-tested, so it can be
 * hidden; its edges are drawn on top of everything, in the part's color,
 * so it stays visible through other geometry.
 */
export function xrayOutline(look: Look): { color: string; opacity: number } | null {
  if (look.opacity >= 1) return null;
  return { color: look.color, opacity: OUTLINE_OPACITY };
}
