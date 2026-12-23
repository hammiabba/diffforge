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

from diffforge import descriptors as descriptor_module
from diffforge import diff as diff_module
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

# Proposed tolerance: this many times the largest noise seen, and never
# below the floor. A suggestion printed in the report, never applied.
PROPOSAL_FACTOR = 3.0
REL_FLOOR = 1e-9
ABS_FLOOR = 1e-7  # OCC's Precision::Confusion, in the field's own units
# Fields judged on the absolute value: rotation has no relative form, and
# the move tolerance it would inform (MOVE_TOL_MM) is in mm.
ABSOLUTE_FIELDS = {"pose_translation_mm", "pose_rotation_deg"}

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


@dataclass(frozen=True)
class FieldSummary:
    """Noise against different-part distance for one field.

    Values are on the field's scale: relative, or absolute for
    ABSOLUTE_FIELDS. noise_max_abs and proposed_abs give the absolute floor
    a relative tolerance needs near zero (D5).
    """

    field: str
    scale: str  # "rel" or "abs"
    noise_n: int
    noise_max: float
    noise_p99: float
    noise_max_abs: float
    distance_n: int
    distance_min: float  # NaN without different-part measurements
    nearest: str  # the closest different-part pair, "" without
    proposed: float
    proposed_abs: float
    flags: tuple[str, ...]

    @property
    def gap(self) -> float:
        """distance_min / noise_max: how many times the noise fits under the distance."""
        if self.distance_n == 0:
            return math.nan
        if self.noise_max == 0:
            return math.inf if self.distance_min > 0 else math.nan
        return self.distance_min / self.noise_max


def summarize(measurements: list[Measurement]) -> list[FieldSummary]:
    """One summary per field, in the order fields first appear."""
    fields = list(dict.fromkeys(m.field for m in measurements))
    return [_summarize_field(name, [m for m in measurements if m.field == name]) for name in fields]


def _summarize_field(name: str, rows: list[Measurement]) -> FieldSummary:
    scale = "abs" if name in ABSOLUTE_FIELDS else "rel"

    def value(m: Measurement) -> float:
        return m.abs_diff if scale == "abs" else m.rel_diff

    noise = [m for m in rows if m.kind == SAME_PART and not math.isnan(value(m))]
    distance = [m for m in rows if m.kind == DIFFERENT_PART and not math.isnan(value(m))]
    noise_values = np.array([value(m) for m in noise])
    noise_max = float(noise_values.max()) if noise else math.nan
    # An observed value, not interpolated, so an infinite entry stays usable.
    noise_p99 = float(np.percentile(noise_values, 99, method="inverted_cdf")) if noise else math.nan
    noise_max_abs = max((m.abs_diff for m in noise), default=math.nan)

    nearest_pair = min(distance, key=value, default=None)
    distance_min = value(nearest_pair) if nearest_pair else math.nan
    nearest = ""
    if nearest_pair:
        nearest = f"{nearest_pair.part_a}-{nearest_pair.source_a} vs {nearest_pair.part_b}-{nearest_pair.source_b}"

    floor = ABS_FLOOR if scale == "abs" else REL_FLOOR
    proposed = max(PROPOSAL_FACTOR * noise_max, floor) if noise else math.nan
    proposed_abs = max(PROPOSAL_FACTOR * noise_max_abs, ABS_FLOOR) if noise else math.nan

    flags = []
    if not noise:
        flags.append("no same-part measurements")
    elif distance and noise_max >= distance_min:
        flags.append("noise overlaps different-part distance")
    elif distance and proposed >= distance_min:
        flags.append("proposed tolerance reaches different-part distance")
    if name == "handedness" and noise and noise_max > 0:
        flags.append("exports of one part disagree on handedness")
    return FieldSummary(
        name, scale, len(noise), noise_max, noise_p99, noise_max_abs, len(distance), distance_min, nearest,
        proposed, proposed_abs, tuple(flags),
    )  # fmt: skip


def render_report(measurements: list[Measurement], summaries: list[FieldSummary]) -> str:
    def pairs(kind: str) -> int:
        return len({(m.part_a, m.source_a, m.part_b, m.source_b) for m in measurements if m.kind == kind})

    files = {(m.part_a, m.source_a) for m in measurements} | {(m.part_b, m.source_b) for m in measurements}
    parts = {part for part, _ in files}
    lines = [
        f"Calibration: {len(files)} files, {len(parts)} parts, "
        f"{pairs(SAME_PART)} same-part pairs, {pairs(DIFFERENT_PART)} different-part pairs.",
        "Noise is the difference between exports of one part; distance is the closest two",
        "different parts come. Values are relative unless the scale says abs.",
        "",
        f"{'field':<22}{'scale':<7}{'noise max':>11}{'noise p99':>11}{'dist min':>11}{'gap':>10}"
        f"{'proposed':>11}{'abs floor':>11}",
    ]
    for s in summaries:
        lines.append(
            f"{s.field:<22}{s.scale:<7}{_num(s.noise_max):>11}{_num(s.noise_p99):>11}{_num(s.distance_min):>11}"
            f"{_gap(s.gap):>10}{_num(s.proposed):>11}{_num(s.proposed_abs):>11}"
        )
    lines += ["", "Closest different parts:"]
    lines += [f"  {s.field}: {s.nearest}" for s in summaries if s.nearest]
    flagged = [s for s in summaries if s.flags]
    lines += ["", "Flags:" if flagged else "Flags: none"]
    lines += [f"  {s.field}: {flag}" for s in flagged for flag in s.flags]
    lines += [
        "",
        f"Proposed = {PROPOSAL_FACTOR:g} x max noise, at least {REL_FLOOR:g} relative and {ABS_FLOOR:g} absolute.",
        "Suggestions only: no threshold in the code is changed. In use now:",
        f"  descriptors REL_TOL {descriptor_module.REL_TOL:g}, ABS_TOL {descriptor_module.ABS_TOL:g}; "
        f"MOVE_TOL_MM {diff_module.MOVE_TOL_MM:g}; ROTATION_TOL_DEG {diff_module.ROTATION_TOL_DEG:g}",
    ]
    return "\n".join(lines) + "\n"


def _num(value: float) -> str:
    if math.isnan(value):
        return "-"
    if math.isinf(value):
        return "inf"
    return f"{value:.2e}"


def _gap(value: float) -> str:
    if math.isnan(value):
        return "-"
    if math.isinf(value):
        return "inf"
    return f"{value:.3g}x"
