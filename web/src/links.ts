import type { Diff } from "./api";
import { itemKey } from "./scene";

type Changelog = Diff["changelog"];

/** A changelog line's id: its section and line index. */
export const lineId = (section: number, line: number) => `${section}-${line}`;

/** The scene keys of the parts a line is about, on both sides. */
export function lineKeys(changelog: Changelog, id: string): Set<string> {
  const [s, l] = id.split("-").map(Number);
  const line = changelog.sections[s]?.lines[l];
  if (line === undefined) return new Set();
  return new Set([...line.before.map((i) => itemKey("before", i)), ...line.after.map((i) => itemKey("after", i))]);
}

/** The ids of every line about the part with this scene key, in changelog order. */
export function linesForKey(changelog: Changelog, key: string): string[] {
  const found: string[] = [];
  changelog.sections.forEach((section, s) =>
    section.lines.forEach((_, l) => {
      if (lineKeys(changelog, lineId(s, l)).has(key)) found.push(lineId(s, l));
    }),
  );
  return found;
}
