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
