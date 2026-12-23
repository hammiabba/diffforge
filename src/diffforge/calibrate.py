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

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from diffforge.descriptors import Descriptors, describe_with_frame
from diffforge.ingest import load_assembly

STEP_SUFFIXES = {".step", ".stp"}
PLACEMENTS_FILE = "placements.json"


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
