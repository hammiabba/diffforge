import { useEffect, useState } from "react";
import { type Commit, fetchBranches, fetchLog } from "./api";
import { defaultPair, orderPair } from "./graph";
import HistoryGraph from "./HistoryGraph";

export default function App() {
  const [commits, setCommits] = useState<Commit[]>([]);
  const [pair, setPair] = useState<{ a: string; b: string } | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetchLog(), fetchBranches()])
      .then(([log, branches]) => {
        setCommits(log);
        setPair(defaultPair(log, branches));
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  const pick = (id: string) => {
    if (pending === null) {
      setPending(id);
    } else {
      setPair(orderPair(commits, pending, id));
      setPending(null);
    }
  };

  return (
    <div className="layout">
      <aside className="panel history">
        <h2>History</h2>
        {error && <p className="error">{error}</p>}
        <HistoryGraph commits={commits} a={pair?.a ?? null} b={pair?.b ?? null} pending={pending} onPick={pick} />
      </aside>
      <main className="panel view">
        <h2>Diff</h2>
      </main>
      <aside className="panel changelog">
        <h2>Changelog</h2>
      </aside>
    </div>
  );
}
