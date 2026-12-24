import { useEffect, useRef } from "react";
import type { Diff } from "./api";
import { KIND_COLORS } from "./colors";
import { lineId } from "./links";

interface Props {
  changelog: Diff["changelog"] | null;
  picked: string[]; // lines about the part clicked in 3D
  onHover: (line: string | null) => void;
}

/** The text report's lines, grouped as `diffforge diff` prints them. */
export default function Changelog({ changelog, picked, onHover }: Props) {
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (picked.length === 0) return;
    list.current?.querySelector(`[data-line="${picked[0]}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [picked]);

  if (changelog === null) return null;
  return (
    <div className="changelog-body" ref={list}>
      <p className="summary">{changelog.summary}</p>
      {changelog.sections.length === 0 && <p className="summary">No changes.</p>}
      {changelog.sections.map((section, s) => (
        <section key={section.kind}>
          <h3>
            <span
              className="swatch"
              style={{ background: KIND_COLORS[section.kind as keyof typeof KIND_COLORS] ?? "transparent" }}
            />
            {section.heading}
          </h3>
          <ul>
            {section.lines.map((line, l) => {
              const id = lineId(s, l);
              return (
                <li
                  key={id}
                  data-line={id}
                  className={picked.includes(id) ? "picked" : undefined}
                  onMouseEnter={() => onHover(id)}
                  onMouseLeave={() => onHover(null)}
                >
                  {line.text}
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </div>
  );
}
