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

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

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
