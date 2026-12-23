"""Measure descriptor noise across exports of the same part (D5).

Input is a folder of STEP files named <part>-<source>.step, for example
bracket-fusion.step and bracket-onshape.step. Files with the same <part>
are the same physical part exported by different tools or settings, so any
descriptor difference between them is export noise. Files of different
parts give the other side: how close two parts that really are different
come in each field. A tolerance has to sit between the two.

The part name is everything before the last "-", so part names may
contain "-" and source names may not. Each file must hold exactly one
part.

An optional placements.json in the folder maps a file stem to the 4x4
world motion (mm) applied to the part in that file relative to the other
exports, for copies that were deliberately rotated or moved. Files not
listed are assumed to sit where the others do. Pose differences are taken
after removing the known motion.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from diffforge.descriptors import GEOMETRY_FIELDS, Descriptors, describe_with_frame
from diffforge.ingest import load_assembly
from diffforge.pose import rotation_deg

STEP_SUFFIXES = {".step", ".stp"}
PLACEMENTS_FILE = "placements.json"

SAME_PART = "same_part"
DIFFERENT_PART = "different_part"

# Handedness of two different parts says nothing about how close they are
# (most parts share one), so it is only measured within a part.
SAME_PART_ONLY = {"handedness"}
# These depend on an arbitrary choice of axes when two principal moments
# tie, so they are skipped for such parts, as the matcher does.
AXIS_DEPENDENT = {"obb_dims", "centroid"}
# Pose of two exports of one part, after removing their known motion.
# Only measured within a part.
POSE_FIELDS = ["pose_translation_mm", "pose_rotation_deg"]

# Column order of the CSV. Scripts read it by these names, so it only grows
# at the end.
CSV_COLUMNS = ["kind", "field", "part_a", "source_a", "part_b", "source_b", "abs_diff", "rel_diff", "note"]


@dataclass(frozen=True)
class Sample:
    """One export of one part."""

    part: str
    source: str
    path: Path
    descriptors: Descriptors
    pose: np.ndarray  # 4x4 world pose of the canonical frame, mm
    motion: np.ndarray  # 4x4 known world motion of this copy, from placements.json

    @property
    def label(self) -> str:
        return f"{self.part}-{self.source}"


def parse_name(path: Path) -> tuple[str, str]:
    """(part, source) from a file named <part>-<source>.step."""
    part, _, source = path.stem.rpartition("-")
    if not part or not source:
        raise ValueError(f"{path.name}: expected a name like <part>-<source>.step")
    return part, source


def load_samples(folder: str | Path) -> list[Sample]:
    """Load and describe every STEP file in `folder`, sorted by part and source."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in STEP_SUFFIXES)
    if not paths:
        raise ValueError(f"no STEP files in {folder}")

    placements = _read_placements(folder, {p.stem for p in paths})
    samples = []
    for path in paths:
        part, source = parse_name(path)
        leaves = load_assembly(path).leaves()
        if len(leaves) != 1:
            raise ValueError(f"{path.name}: expected one part, found {len(leaves)}")
        (leaf,) = leaves
        descriptors, frame = describe_with_frame(leaf.shape)
        motion = placements.get(path.stem, np.eye(4))
        samples.append(Sample(part, source, path, descriptors, leaf.world_transform @ frame, motion))
    return sorted(samples, key=lambda s: (s.part, s.source))


def _read_placements(folder: Path, stems: set[str]) -> dict[str, np.ndarray]:
    path = folder / PLACEMENTS_FILE
    if not path.exists():
        return {}
    out = {}
    for stem, matrix in json.loads(path.read_text()).items():
        if stem not in stems:
            # A typo here would silently turn a known move into pose noise.
            raise ValueError(f"{PLACEMENTS_FILE}: no STEP file named {stem}")
        m = np.array(matrix, dtype=float)
        if m.shape != (4, 4):
            raise ValueError(f"{PLACEMENTS_FILE}: {stem} is not a 4x4 matrix")
        out[stem] = m
    return out


@dataclass(frozen=True)
class Measurement:
    """Difference in one field between two exports.

    abs_diff is in the field's units (mm, mm^2, mm^3, mm^5, a count).
    rel_diff is dimensionless: the difference over the larger magnitude,
    except for the centroid offset, which sits near zero and is divided by
    the part's largest OBB dim. NaN means not measured; note says why.
    """

    kind: str  # SAME_PART or DIFFERENT_PART
    field: str
    part_a: str
    source_a: str
    part_b: str
    source_b: str
    abs_diff: float
    rel_diff: float
    note: str = ""


def measure(samples: list[Sample]) -> list[Measurement]:
    """Every field of every pair of samples: same-part pairs first, then different-part pairs."""
    pairs = list(itertools.combinations(samples, 2))
    out = []
    for a, b in pairs:
        if a.part == b.part:
            out.extend(_measure_pair(SAME_PART, a, b))
    for a, b in pairs:
        if a.part != b.part:
            out.extend(_measure_pair(DIFFERENT_PART, a, b))
    return out


def _measure_pair(kind: str, a: Sample, b: Sample) -> list[Measurement]:
    out = []
    for name in GEOMETRY_FIELDS:
        if kind == DIFFERENT_PART and name in SAME_PART_ONLY:
            continue
        absolute, relative, note = field_difference(name, a.descriptors, b.descriptors)
        out.append(Measurement(kind, name, a.part, a.source, b.part, b.source, absolute, relative, note))
    if kind == SAME_PART:
        for name, (absolute, relative, note) in zip(POSE_FIELDS, pose_difference(a, b)):
            out.append(Measurement(kind, name, a.part, a.source, b.part, b.source, absolute, relative, note))
    return out


def pose_difference(a: Sample, b: Sample) -> list[tuple[float, float, str]]:
    """Translation and rotation between two poses of one part, after the known motions.

    a's pose is carried by b's motion relative to a's, so for a perfect
    export it lands exactly on b's pose. Translation is in mm, and relative
    to the part's largest OBB dim. Rotation is in degrees, ignoring
    rotations a's symmetry hides (as the diff does); it has no relative
    form and is NaN when the part's orientation is undefined.
    """
    expected = b.motion @ np.linalg.inv(a.motion) @ a.pose
    translation = float(np.linalg.norm(b.pose[:3, 3] - expected[:3, 3]))
    size = max(max(a.descriptors.obb_dims), max(b.descriptors.obb_dims))
    rotation = rotation_deg(expected, b.pose, a.descriptors)
    rotation_entry = (math.nan, math.nan, "orientation undefined") if rotation is None else (rotation, math.nan, "")
    return [(translation, translation / size, ""), rotation_entry]


def field_difference(name: str, a: Descriptors, b: Descriptors) -> tuple[float, float, str]:
    """(absolute, relative, note) difference of one descriptor field."""
    if name in AXIS_DEPENDENT and (a.inertia_degenerate or b.inertia_degenerate):
        return math.nan, math.nan, "inertia_degenerate"
    x, y = getattr(a, name), getattr(b, name)
    if name == "handedness":
        if x is None or y is None:
            return math.nan, math.nan, "handedness unknown"
        differ = float(x != y)
        return differ, differ, ""
    if name == "cylinder_radii":
        return _radii_difference(x, y)
    if name == "centroid":
        absolute = float(np.max(np.abs(np.subtract(x, y))))
        return absolute, absolute / max(max(a.obb_dims), max(b.obb_dims)), ""
    x, y = np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(y, dtype=float))
    return float(np.max(np.abs(x - y))), _relative(x, y), ""


def _relative(x: np.ndarray, y: np.ndarray) -> float:
    """Largest per-component |x - y| / max(|x|, |y|); 0 where both are 0."""
    scale = np.maximum(np.abs(x), np.abs(y))
    diff = np.abs(x - y)
    ratio = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 0)
    return float(np.max(ratio))


def _radii_difference(x: tuple[float, ...], y: tuple[float, ...]) -> tuple[float, float, str]:
    """Hausdorff distance between the two sets of cylinder radii.

    Every radius on each side is paired with the nearest radius on the
    other side, so a cylinder written as two half faces by one kernel and
    as one face by another adds no difference. With cylinders on one side
    only, the difference is infinite.
    """
    if not x and not y:
        return 0.0, 0.0, ""
    if not x or not y:
        return math.inf, math.inf, "cylinders on one side only"
    absolute = relative = 0.0
    for here, there in ((x, y), (y, x)):
        for r in here:
            nearest = min(there, key=lambda s: abs(s - r))
            absolute = max(absolute, abs(r - nearest))
            relative = max(relative, abs(r - nearest) / max(r, nearest))
    return absolute, relative, ""


def write_csv(measurements: list[Measurement], path: str | Path) -> None:
    """One row per measurement. NaN (not measured) is written as an empty cell."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for m in measurements:
            writer.writerow([_cell(getattr(m, column)) for column in CSV_COLUMNS])


def _cell(value) -> str:
    if isinstance(value, float):
        # repr keeps every digit, so a value read back is the value measured.
        return "" if math.isnan(value) else repr(value)
    return str(value)
