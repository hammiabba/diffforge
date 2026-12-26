"""Evaluation: how often diff() reports what really changed.

A case is a folder holding a.step, b.step and expected.json, the changes
that turn a into b, written by whatever built the files (never by running
diff). Parts are named by their instance names, which must be unique on
each side of a case, because instance ids only mean something within one
commit.

expected.json:

    {
      "id": "s0-003-move",              # optional, defaults to the folder name
      "category": "move",                # free text, used to group results
      "changes": [
        {"kind": "moved", "before": "bracket", "after": "bracket",
         "detail": {"distance_mm": {"value": 5.0, "tol": 0.001}}}
      ],
      "pairs": [["plate", "plate"], ["bracket", "bracket"]]
    }

`before` and `after` are instance names in a and b (null for an added or
removed part). Detail keys are the flat names in DETAIL_KEYS; a value is
a number, a list of numbers (compared element by element after sorting)
or a string (compared exactly), and `tol` is the absolute tolerance for
numbers. `pairs` is optional: the leaves that are the same part in a and
b, which the matcher should pair; without it, matching accuracy is not
measured for the case.

This module only measures. It changes no threshold: tuning thresholds to
the evaluation set would make the numbers meaningless (see the spec).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from diffforge.diff import compare
from diffforge.model import ChangeRecord, Tree
from diffforge.store import Repo

KINDS = (
    "added",
    "removed",
    "moved",
    "geometry_changed",
    "renamed",
    "material_changed",
    "restructured",
    "ambiguous",
)

# Flat detail keys a case can check, per kind.
DETAIL_KEYS = {
    "moved": ("distance_mm", "rotation_deg"),
    "geometry_changed": ("radii_removed", "radii_added", "volume_delta"),
    "material_changed": ("material_before", "material_after"),
}


@dataclass(frozen=True)
class Check:
    """An expected detail value and the absolute tolerance on it."""

    value: float | list[float] | str
    tol: float = 0.0


@dataclass(frozen=True)
class Expected:
    kind: str
    before: str | None  # instance name in a
    after: str | None  # instance name in b
    detail: dict[str, Check] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.kind}({_identity(self.before, self.after)})"


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    a: Path
    b: Path
    expected: tuple[Expected, ...]
    pairs: tuple[tuple[str, str], ...] | None  # None: not given
    info: dict = field(default_factory=dict)  # anything else in expected.json


def load_case(folder: str | Path) -> Case:
    folder = Path(folder)
    for name in ("a.step", "b.step", "expected.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{folder}: case has no {name}")
    data = json.loads((folder / "expected.json").read_text())
    expected = tuple(_expected(item, folder) for item in data.get("changes", []))
    pairs = data.get("pairs")
    known = {"id", "category", "changes", "pairs"}
    return Case(
        id=data.get("id", folder.name),
        category=data.get("category", ""),
        a=folder / "a.step",
        b=folder / "b.step",
        expected=expected,
        pairs=None if pairs is None else tuple((p[0], p[1]) for p in pairs),
        info={k: v for k, v in data.items() if k not in known},
    )


def load_cases(folder: str | Path) -> list[Case]:
    """Every case folder directly inside `folder`, in name order."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no such folder: {folder}")
    cases = [load_case(p) for p in sorted(folder.iterdir()) if (p / "expected.json").is_file()]
    if not cases:
        raise ValueError(f"{folder}: no case folders (a.step, b.step, expected.json)")
    return cases


def _expected(item: dict, folder: Path) -> Expected:
    kind = item["kind"]
    if kind not in KINDS:
        raise ValueError(f"{folder}: unknown change kind {kind!r}")
    detail = {}
    for key, check in item.get("detail", {}).items():
        if key not in DETAIL_KEYS.get(kind, ()):
            raise ValueError(f"{folder}: {kind} has no detail {key!r}")
        detail[key] = Check(check["value"], float(check.get("tol", 0.0)))
    return Expected(kind, item.get("before"), item.get("after"), detail)


def _identity(before: str | None, after: str | None) -> str:
    if before == after or after is None:
        return str(before)
    if before is None:
        return str(after)
    return f"{before} -> {after}"


# --- scoring one case ---------------------------------------------------------

# Stands for "no record" in the confusion table: an expected change nothing
# was reported for, or a reported change nothing was expected for.
NONE = "none"


@dataclass(frozen=True)
class Predicted:
    """A ChangeRecord with instance ids replaced by names and detail flattened."""

    kind: str
    before: str | None
    after: str | None
    detail: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.kind}({_identity(self.before, self.after)})"


@dataclass(frozen=True)
class DetailResult:
    kind: str
    key: str
    part: str
    expected: object
    reported: object
    tol: float
    error: float  # absolute; inf when the value is missing or of another shape

    @property
    def ok(self) -> bool:
        return self.error <= self.tol


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    category: str
    expected: tuple[Expected, ...]
    reported: tuple[Predicted, ...]
    hits: tuple[tuple[Expected, Predicted], ...]  # same kind, same parts
    missed: tuple[Expected, ...]
    spurious: tuple[Predicted, ...]
    # (expected kind or NONE, reported kind or NONE), one per hit, miss and
    # spurious record; a miss and a spurious record on the same part are
    # one entry, so a wrong kind shows off the diagonal.
    confusion: tuple[tuple[str, str], ...]
    details: tuple[DetailResult, ...]
    # Leaf pairing, by name; None when the case gives no ground truth pairs.
    pairs_truth: int | None = None
    pairs_wrong: tuple[tuple[str, str], ...] = ()  # paired by the matcher, not the same part
    pairs_missed: tuple[tuple[str, str], ...] = ()  # the same part, not paired as trusted
    error: str | None = None  # the case could not be run
    seconds: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def pairs_correct(self) -> int | None:
        return None if self.pairs_truth is None else self.pairs_truth - len(self.pairs_missed)

    @property
    def ambiguous(self) -> int:
        return sum(1 for p in self.reported if p.kind == "ambiguous")

    @property
    def passed(self) -> bool:
        return (
            self.error is None
            and not self.missed
            and not self.spurious
            and all(d.ok for d in self.details)
            and not self.pairs_wrong
            and not self.pairs_missed
        )


def score_case(
    case_id: str,
    category: str,
    expected: tuple[Expected, ...] | list[Expected],
    reported: tuple[Predicted, ...] | list[Predicted],
    truth_pairs: tuple[tuple[str, str], ...] | None = None,
    matched_pairs: tuple[tuple[str, str], ...] | list[tuple[str, str]] = (),
) -> CaseScore:
    """Score reported records against expected ones.

    A reported record is a hit when its kind and both part names equal an
    expected record's; each record counts once. matched_pairs are the
    matcher's trusted leaf pairs (an ambiguous pick is not trusted).
    """
    expected, reported = tuple(expected), tuple(reported)
    open_reported = list(range(len(reported)))
    hits, missed = [], []
    for e in expected:
        i = next((i for i in open_reported if _same(e, reported[i])), None)
        if i is None:
            missed.append(e)
        else:
            open_reported.remove(i)
            hits.append((e, reported[i]))
    spurious = [reported[i] for i in open_reported]

    confusion = [(e.kind, e.kind) for e, _ in hits]
    # Pair each miss with a leftover record on the same part, so a change
    # reported as the wrong kind is one off-diagonal entry, not two.
    leftover = list(spurious)
    for e in missed:
        p = next((p for p in leftover if _parts(e) & _parts(p)), None)
        if p is None:
            confusion.append((e.kind, NONE))
        else:
            leftover.remove(p)
            confusion.append((e.kind, p.kind))
    confusion += [(NONE, p.kind) for p in leftover]

    details = tuple(_check(e, p, key, check) for e, p in hits for key, check in e.detail.items())

    pairs_truth, pairs_wrong, pairs_missed = None, (), ()
    if truth_pairs is not None:
        truth, matched = set(truth_pairs), set(matched_pairs)
        pairs_truth = len(truth)
        pairs_wrong = tuple(sorted(matched - truth))
        pairs_missed = tuple(sorted(truth - matched))
    return CaseScore(
        case_id,
        category,
        expected,
        reported,
        tuple(hits),
        tuple(missed),
        tuple(spurious),
        tuple(confusion),
        details,
        pairs_truth,
        pairs_wrong,
        pairs_missed,
    )


def _same(e: Expected, p: Predicted) -> bool:
    return e.kind == p.kind and e.before == p.before and e.after == p.after


def _parts(record: Expected | Predicted) -> set[str]:
    return {name for name in (record.before, record.after) if name is not None}


def _check(e: Expected, p: Predicted, key: str, check: Check) -> DetailResult:
    reported = p.detail.get(key)
    part = _identity(e.before, e.after)
    return DetailResult(e.kind, key, part, check.value, reported, check.tol, detail_error(check.value, reported))


def detail_error(expected, reported) -> float:
    """Absolute error of a reported detail value; inf when it cannot be compared."""
    if expected is None or isinstance(expected, str):
        return 0.0 if reported == expected else math.inf
    if reported is None or isinstance(reported, str):
        return math.inf
    if isinstance(expected, list):
        if not isinstance(reported, list | tuple) or len(reported) != len(expected):
            return math.inf
        return max((abs(x - y) for x, y in zip(sorted(expected), sorted(reported))), default=0.0)
    if isinstance(reported, list | tuple):
        return math.inf
    return abs(float(reported) - float(expected))


# --- summary over many cases ------------------------------------------------


@dataclass(frozen=True)
class KindScore:
    kind: str  # a change kind, or "all"
    expected: int
    reported: int
    hits: int

    @property
    def precision(self) -> float:
        return _ratio(self.hits, self.reported)

    @property
    def recall(self) -> float:
        return _ratio(self.hits, self.expected)


@dataclass(frozen=True)
class DetailStats:
    kind: str
    key: str
    n: int
    mean_error: float  # over the values that could be compared
    max_error: float
    outside_tol: int


@dataclass(frozen=True)
class Summary:
    cases: int
    passed: int
    errors: int  # cases that could not be run
    kinds: tuple[KindScore, ...]
    overall: KindScore
    pairs_truth: int
    pairs_correct: int
    pairs_wrong: int
    zero_change_cases: int
    false_change_cases: int  # zero-change cases with any record reported
    ambiguous_cases: int  # cases with an ambiguous record
    confusion: dict[tuple[str, str], int]
    details: tuple[DetailStats, ...]
    categories: tuple[tuple[str, int, int], ...]  # (category, cases, passed)

    @property
    def matching_accuracy(self) -> float:
        return _ratio(self.pairs_correct, self.pairs_truth)

    @property
    def false_change_rate(self) -> float:
        return _ratio(self.false_change_cases, self.zero_change_cases)

    @property
    def ambiguity_rate(self) -> float:
        return _ratio(self.ambiguous_cases, self.cases - self.errors)


def summarize(scores: list[CaseScore]) -> Summary:
    run = [s for s in scores if s.error is None]
    kinds = []
    for kind in KINDS:
        expected = sum(1 for s in run for e in s.expected if e.kind == kind)
        reported = sum(1 for s in run for p in s.reported if p.kind == kind)
        hits = sum(1 for s in run for e, _ in s.hits if e.kind == kind)
        if expected or reported:
            kinds.append(KindScore(kind, expected, reported, hits))
    overall = KindScore(
        "all",
        sum(k.expected for k in kinds),
        sum(k.reported for k in kinds),
        sum(k.hits for k in kinds),
    )
    confusion: dict[tuple[str, str], int] = {}
    for s in run:
        for cell in s.confusion:
            confusion[cell] = confusion.get(cell, 0) + 1
    measured = [s for s in run if s.pairs_truth is not None]
    zero = [s for s in run if not s.expected]
    categories = {}
    for s in scores:
        cases, passed = categories.get(s.category, (0, 0))
        categories[s.category] = (cases + 1, passed + s.passed)
    return Summary(
        cases=len(scores),
        passed=sum(s.passed for s in scores),
        errors=len(scores) - len(run),
        kinds=tuple(kinds),
        overall=overall,
        pairs_truth=sum(s.pairs_truth for s in measured),
        pairs_correct=sum(s.pairs_correct for s in measured),
        pairs_wrong=sum(len(s.pairs_wrong) for s in measured),
        zero_change_cases=len(zero),
        false_change_cases=sum(1 for s in zero if s.reported),
        ambiguous_cases=sum(1 for s in run if s.ambiguous),
        confusion=confusion,
        details=_detail_stats([d for s in run for d in s.details]),
        categories=tuple((c, n, p) for c, (n, p) in sorted(categories.items())),
    )


def _detail_stats(results: list[DetailResult]) -> tuple[DetailStats, ...]:
    groups: dict[tuple[str, str], list[DetailResult]] = {}
    for d in results:
        groups.setdefault((d.kind, d.key), []).append(d)
    out = []
    for (kind, key), group in sorted(groups.items()):
        finite = [d.error for d in group if math.isfinite(d.error)]
        mean = sum(finite) / len(finite) if finite else math.nan
        largest = max(d.error for d in group)
        out.append(DetailStats(kind, key, len(group), mean, largest, sum(1 for d in group if not d.ok)))
    return tuple(out)


def gate(
    summary: Summary,
    min_precision: float | None = None,
    min_recall: float | None = None,
    max_false_change_rate: float | None = None,
) -> list[str]:
    """Reasons the run falls short of the given limits; empty if it meets them all.

    A regression gate for CI: the limits are the numbers a known-good run
    achieved, not targets. A measure that could not be computed (no records
    reported, no zero-change cases) fails a limit set on it, since the gate
    can't vouch for what it didn't measure. Cases that could not run fail
    any gate.
    """
    out = []
    if summary.errors and (min_precision, min_recall, max_false_change_rate) != (None, None, None):
        out.append(f"{summary.errors} case(s) could not be run")
    checks = (
        ("precision", summary.overall.precision, min_precision, False),
        ("recall", summary.overall.recall, min_recall, False),
        ("false-change rate", summary.false_change_rate, max_false_change_rate, True),
    )
    for name, value, limit, is_max in checks:
        if limit is None:
            continue
        if math.isnan(value):
            out.append(f"{name} was not measured (limit {limit:g})")
        elif (value > limit) if is_max else (value < limit):
            out.append(f"{name} {value:.3f} is {'above' if is_max else 'below'} {limit:g}")
    return out


def _ratio(n: int, d: int) -> float:
    return n / d if d else math.nan


# --- output -------------------------------------------------------------------


def render_summary(summary: Summary) -> str:
    s = summary
    lines = [f"## Evaluation: {s.cases} cases, {s.passed} passed", ""]
    if s.errors:
        lines += [f"{s.errors} cases could not be run (listed below).", ""]
    lines += ["| kind | expected | reported | hits | precision | recall |", "|---|---:|---:|---:|---:|---:|"]
    for k in (*s.kinds, s.overall):
        name = "**all**" if k.kind == "all" else k.kind
        lines.append(f"| {name} | {k.expected} | {k.reported} | {k.hits} | {_num(k.precision)} | {_num(k.recall)} |")
    lines += [
        "",
        "| measure | value |",
        "|---|---|",
        f"| matching accuracy | {_num(s.matching_accuracy)} ({s.pairs_correct} of {s.pairs_truth} pairs right, "
        f"{s.pairs_wrong} wrong pairs) |",
        f"| false-change rate, zero-change cases | {_num(s.false_change_rate)} "
        f"({s.false_change_cases} of {s.zero_change_cases}) |",
        f"| ambiguity rate, cases with an ambiguous record | {_num(s.ambiguity_rate)} "
        f"({s.ambiguous_cases} of {s.cases - s.errors}) |",
        "",
        "| category | cases | passed |",
        "|---|---:|---:|",
    ]
    lines += [f"| {c or '(none)'} | {n} | {p} |" for c, n, p in s.categories]
    lines += ["", *_render_confusion(s.confusion)]
    if s.details:
        lines += [
            "",
            "| detail | checked | mean error | max error | outside tolerance |",
            "|---|---:|---:|---:|---:|",
        ]
        for d in s.details:
            lines.append(f"| {d.kind}.{d.key} | {d.n} | {_num(d.mean_error)} | {_num(d.max_error)} | {d.outside_tol} |")
    return "\n".join(lines) + "\n"


def _render_confusion(confusion: dict[tuple[str, str], int]) -> list[str]:
    """Expected kind (rows) against reported kind (columns); `none` is no record."""
    used = {k for cell in confusion for k in cell}
    order = [k for k in KINDS if k in used] + [NONE]
    rows = [k for k in order if any(e == k for e, _ in confusion)]
    columns = [k for k in order if any(r == k for _, r in confusion)]
    lines = [
        "Confusion: expected kind (rows) against reported kind (columns); none = no record.",
        "",
        "| expected \\ reported | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for e in rows:
        lines.append(f"| {e} | " + " | ".join(str(confusion.get((e, r), "")) for r in columns) + " |")
    return lines


def render_failures(scores: list[CaseScore]) -> str:
    """Every failing case with what was expected and what was reported."""
    failing = [s for s in scores if not s.passed]
    if not failing:
        return "No failing cases.\n"
    lines = [f"## Failing cases ({len(failing)})", ""]
    for s in failing:
        lines.append(f"- {s.case_id} ({s.category})")
        if s.error is not None:
            lines.append(f"  - could not run: {s.error}")
            continue
        lines.append(f"  - expected: {_labels(s.expected)}")
        lines.append(f"  - reported: {_labels(s.reported)}")
        lines += [f"  - {problem}" for problem in problems(s)]
    return "\n".join(lines) + "\n"


def problems(score: CaseScore) -> list[str]:
    out = []
    if score.missed:
        out.append(f"missed: {_labels(score.missed)}")
    if score.spurious:
        out.append(f"not expected: {_labels(score.spurious)}")
    for d in score.details:
        if not d.ok:
            out.append(f"{d.kind}.{d.key} of {d.part}: expected {_value(d.expected)}, reported {_value(d.reported)}")
    if score.pairs_wrong:
        out.append("wrongly paired: " + ", ".join(f"{a} -> {b}" for a, b in score.pairs_wrong))
    if score.pairs_missed:
        out.append("not paired (as trusted): " + ", ".join(f"{a} -> {b}" for a, b in score.pairs_missed))
    return out


CSV_COLUMNS = [
    "case_id",
    "category",
    "passed",
    "expected",
    "reported",
    "hits",
    "missed",
    "spurious",
    "detail_failures",
    "pairs_truth",
    "pairs_correct",
    "pairs_wrong",
    "ambiguous",
    "seconds",
    "error",
    "expected_changes",
    "reported_changes",
    "problems",
]


def write_csv(scores: list[CaseScore], path: str | Path) -> None:
    """One row per case."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for s in scores:
            writer.writerow(
                [
                    s.case_id,
                    s.category,
                    int(s.passed),
                    len(s.expected),
                    len(s.reported),
                    len(s.hits),
                    len(s.missed),
                    len(s.spurious),
                    sum(1 for d in s.details if not d.ok),
                    "" if s.pairs_truth is None else s.pairs_truth,
                    "" if s.pairs_correct is None else s.pairs_correct,
                    len(s.pairs_wrong),
                    s.ambiguous,
                    f"{s.seconds:.3f}",
                    s.error or "",
                    _labels(s.expected),
                    _labels(s.reported),
                    "; ".join(problems(s)),
                ]
            )


def _labels(records) -> str:
    return ", ".join(r.label for r in records) if records else "(none)"


def _value(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    return repr(value) if isinstance(value, str) else str(value)


def _num(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    if math.isinf(value):
        return "inf"
    if value == 0 or 1e-3 <= abs(value) < 1e4:
        return f"{value:.3f}"
    return f"{value:.2e}"


# --- running cases ------------------------------------------------------------

AUTHOR = "diffforge eval <eval@localhost>"


def run_case(case: Case) -> CaseScore:
    """Commit a and b into a scratch repository, diff them and score the result.

    Each case gets its own repository: within one, a part takes the
    PartRecord of an earlier part that matches it within tolerance, so
    cases sharing a store could change each other's results.
    """
    start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="diffforge-eval-") as scratch:
            repo = Repo.init(scratch, author=AUTHOR)
            a = repo.commit(case.a, "a")
            b = repo.commit(case.b, "b")
            comparison = compare(repo, a.id, b.id)
        names_a = unique_names(comparison.tree_a.tree, "a")
        names_b = unique_names(comparison.tree_b.tree, "b")
    except Exception as error:  # one unreadable case must not stop a run of hundreds
        score = score_case(case.id, case.category, case.expected, ())
        error = f"{type(error).__name__}: {error}"
        return dataclasses.replace(score, error=error, seconds=time.perf_counter() - start, info=case.info)
    reported = [predicted(r, names_a, names_b) for r in comparison.records]
    matched = [(names_a[p.before], names_b[p.after]) for p in comparison.matching.matched]
    score = score_case(case.id, case.category, case.expected, reported, case.pairs, matched)
    return dataclasses.replace(score, seconds=time.perf_counter() - start, info=case.info)


def unique_names(tree: Tree, side: str) -> dict[int, str]:
    """Instance name by instance_id. Cases name parts, so a repeated name can't be scored."""
    names = {node.instance_id: node.name for node in tree.nodes}
    seen = set()
    for name in names.values():
        if name in seen:
            raise ValueError(f"{side}.step: instance name {name!r} is used more than once")
        seen.add(name)
    return names


def predicted(record: ChangeRecord, names_a: dict[int, str], names_b: dict[int, str]) -> Predicted:
    before = None if record.before_ref is None else names_a[record.before_ref]
    after = None if record.after_ref is None else names_b[record.after_ref]
    d = record.detail
    if record.kind == "moved":
        detail = {"distance_mm": d["distance_mm"], "rotation_deg": d["rotation_deg"]}
    elif record.kind == "geometry_changed":
        radii = d["cylinder_radii"]
        detail = {"radii_removed": radii["removed"], "radii_added": radii["added"], "volume_delta": d["volume_delta"]}
    elif record.kind == "material_changed":
        detail = {"material_before": d["before"]["name"], "material_after": d["after"]["name"]}
    else:
        detail = {}
    return Predicted(record.kind, before, after, detail)


def run_cases(cases: list[Case], progress=None) -> list[CaseScore]:
    scores = []
    for i, case in enumerate(cases):
        scores.append(run_case(case))
        if progress is not None:
            progress(i + 1, len(cases), scores[-1])
    return scores


# --- move-distance sweep -------------------------------------------------------


@dataclass(frozen=True)
class SweepRow:
    distance_mm: float
    trials: int
    detected: int  # trials whose move was reported as a move of the right part
    max_error_mm: float  # largest distance error among detected trials; NaN if none

    @property
    def reliable(self) -> bool:
        return self.detected == self.trials


def sweep_rows(scores: list[CaseScore]) -> list[SweepRow]:
    """Detection per move distance, from cases with a `sweep_mm` entry."""
    groups: dict[float, list[CaseScore]] = {}
    for s in scores:
        if "sweep_mm" in s.info:
            groups.setdefault(float(s.info["sweep_mm"]), []).append(s)
    rows = []
    for distance, group in sorted(groups.items()):
        errors = [d.error for s in group for d in s.details if d.kind == "moved" and d.key == "distance_mm"]
        detected = sum(1 for s in group if any(e.kind == "moved" for e, _ in s.hits))
        rows.append(SweepRow(distance, len(group), detected, max(errors) if errors else math.nan))
    return rows


def smallest_reliable_move(rows: list[SweepRow]) -> float | None:
    """The smallest distance from which every trial, at it and at every larger distance, was detected."""
    smallest = None
    for row in reversed(rows):
        if not row.reliable:
            break
        smallest = row.distance_mm
    return smallest


def render_sweep(rows: list[SweepRow]) -> str:
    lines = [
        "## Move sweep",
        "",
        "| move (mm) | trials | detected | max distance error (mm) |",
        "|---:|---:|---:|---:|",
    ]
    lines += [f"| {r.distance_mm:g} | {r.trials} | {r.detected} | {_num(r.max_error_mm)} |" for r in rows]
    smallest = smallest_reliable_move(rows)
    lines += ["", "Smallest move detected in every trial, at it and above: " + ("none" if smallest is None else f"{smallest:g} mm")]
    return "\n".join(lines) + "\n"
