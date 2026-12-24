import type { Commit } from "./api";
import { layoutGraph } from "./graph";

const ROW = 30; // px per commit
const LANE = 16; // px per lane
const PAD = 12;
const RADIUS = 5;

interface Props {
  commits: Commit[];
  a: string | null;
  b: string | null;
  pending: string | null; // first of two clicks, waiting for the second
  onPick: (id: string) => void;
}

/** Commits as a DAG, newest at the top. Click two commits to compare them. */
export default function HistoryGraph({ commits, a, b, pending, onPick }: Props) {
  const layout = layoutGraph(commits);
  const x = (col: number) => PAD + col * LANE;
  const y = (row: number) => ROW / 2 + row * ROW;
  const graphWidth = PAD * 2 + Math.max(0, layout.width - 1) * LANE;

  return (
    <div className="history-graph">
      <p className="hint">{pending ? "Click a second commit to compare." : "Click two commits to compare them."}</p>
      <div className="graph-rows" style={{ height: commits.length * ROW }}>
        <svg className="graph-lines" width={graphWidth} height={commits.length * ROW}>
          {layout.edges.map((edge) => (
            <polyline
              key={`${edge.from} ${edge.to}`}
              points={edge.points.map(([col, row]) => `${x(col)},${y(row)}`).join(" ")}
              fill="none"
              stroke="#97a0af"
              strokeWidth={1.5}
            />
          ))}
          {layout.nodes.map((node) => (
            <circle
              key={node.commit.id}
              cx={x(node.col)}
              cy={y(node.row)}
              r={RADIUS}
              className={node.commit.id === pending ? "node pending" : "node"}
            />
          ))}
        </svg>
        {layout.nodes.map((node) => {
          const id = node.commit.id;
          const role = id === a && id === b ? "A B" : id === a ? "A" : id === b ? "B" : null;
          return (
            <button
              key={id}
              className={`graph-row${role ? " selected" : ""}${id === pending ? " pending" : ""}`}
              style={{ top: node.row * ROW, height: ROW, paddingLeft: graphWidth }}
              title={`${id}\n${node.commit.author}\n${node.commit.timestamp}\n\n${node.commit.message}`}
              onClick={() => onPick(id)}
            >
              {role && <span className="role">{role}</span>}
              {node.commit.branches.map((name) => (
                <span key={name} className="branch">
                  {name}
                </span>
              ))}
              <span className="message">{node.commit.message.split("\n")[0]}</span>
              <span className="sha">{id.slice(0, 7)}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
