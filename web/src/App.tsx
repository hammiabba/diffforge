import { useCallback, useEffect, useMemo, useState } from "react";
import { type Commit, type Diff, fetchBranches, fetchDiff, fetchLog } from "./api";
import { KIND_COLORS } from "./colors";
import { defaultPair, orderPair } from "./graph";
import Changelog from "./Changelog";
import HistoryGraph from "./HistoryGraph";
import { lineKeys, linesForKey } from "./links";
import { motionLines, sceneItems } from "./scene";
import Viewer3D from "./Viewer3D";

const LEGEND: [string, string][] = [
  ["added", KIND_COLORS.added],
  ["removed (A)", KIND_COLORS.removed],
  ["moved", KIND_COLORS.moved],
  ["geometry", KIND_COLORS.geometry_changed],
  ["material", KIND_COLORS.material_changed],
  ["ambiguous", KIND_COLORS.ambiguous],
  ["unchanged", KIND_COLORS.unchanged],
];

export default function App() {
  const [commits, setCommits] = useState<Commit[]>([]);
  const [pair, setPair] = useState<{ a: string; b: string } | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [diff, setDiff] = useState<Diff | null>(null);
  const [showUnchanged, setShowUnchanged] = useState(true);
  const [fitRequest, setFitRequest] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetchLog(), fetchBranches()])
      .then(([log, branches]) => {
        setCommits(log);
        setPair(defaultPair(log, branches));
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (pair === null) return;
    let stale = false;
    fetchDiff(pair.a, pair.b)
      .then((found) => {
        if (!stale) {
          setDiff(found);
          setSelected(null);
          setHovered(null);
        }
      })
      .catch((e: Error) => setError(e.message));
    return () => {
      stale = true;
    };
  }, [pair]);

  const pick = (id: string) => {
    if (pending === null) {
      setPending(id);
    } else {
      setPair(orderPair(commits, pending, id));
      setPending(null);
    }
  };

  const items = useMemo(() => (diff ? sceneItems(diff, showUnchanged) : []), [diff, showUnchanged]);
  const motion = useMemo(() => (diff ? motionLines(diff) : []), [diff]);
  // The parts of the hovered line, and the part clicked in 3D.
  const highlighted = useMemo(() => {
    const keys = diff && hovered ? lineKeys(diff.changelog, hovered) : new Set<string>();
    if (selected) keys.add(selected);
    return keys;
  }, [diff, hovered, selected]);
  const picked = useMemo(() => (diff && selected ? linesForKey(diff.changelog, selected) : []), [diff, selected]);
  const onError = useCallback((message: string) => setError(message), []);

  return (
    <div className="layout">
      <aside className="panel history">
        <h2>History</h2>
        <HistoryGraph commits={commits} a={pair?.a ?? null} b={pair?.b ?? null} pending={pending} onPick={pick} />
      </aside>
      <main className="panel view">
        <div className="toolbar">
          <span className="pair">
            {diff ? (
              <>
                A <code>{diff.a.slice(0, 7)}</code> → B <code>{diff.b.slice(0, 7)}</code>
              </>
            ) : (
              "No commits yet"
            )}
          </span>
          <label>
            <input type="checkbox" checked={showUnchanged} onChange={(e) => setShowUnchanged(e.target.checked)} /> show
            unchanged
          </label>
          <button onClick={() => setFitRequest((n) => n + 1)}>Fit to view</button>
        </div>
        {error && <p className="error">{error}</p>}
        <Viewer3D
          items={items}
          motion={motion}
          diffKey={diff ? `${diff.a} ${diff.b}` : ""}
          highlighted={highlighted}
          fitRequest={fitRequest}
          onPick={setSelected}
          onError={onError}
        />
        <ul className="legend">
          {LEGEND.map(([name, color]) => (
            <li key={name}>
              <span className="swatch" style={{ background: color }} />
              {name}
            </li>
          ))}
        </ul>
      </main>
      <aside className="panel changelog">
        <h2>Changelog</h2>
        <Changelog changelog={diff?.changelog ?? null} picked={picked} onHover={setHovered} />
      </aside>
    </div>
  );
}
