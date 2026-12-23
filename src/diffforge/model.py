"""Manifest types (Commit, Tree, AssemblyNode, PartRecord), their JSON form and their hashes.

Hashes are a fast exact-match path only. Anything that can carry float noise
(descriptors, transforms) is quantized before it is hashed, and stored raw.
Identity and "changed" decisions compare raw values with tolerances.

Every hash is sha256 over canonical JSON: sorted keys, no whitespace, UTF-8.
Hashed payloads never contain floats: quantized values are integers or
strings in a fixed format, so the same values always give the same bytes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields

from diffforge.descriptors import ABS_TOL, GEOMETRY_FIELDS, REL_TOL, Descriptors

# Transform quantization for hashing: rotation entries are dimensionless,
# translations are in mm.
ROTATION_QUANTUM = 1e-9
TRANSLATION_QUANTUM_MM = 1e-6

# Descriptor quantization for the PartRecord key: 8 significant digits.
# A bucket is then at most 1e-7 of the value wide, finer than REL_TOL, and
# values below ABS_TOL / 2 count as zero, so two descriptors with the same
# key always pass descriptors.mismatches(). The reverse does not hold: two
# values either side of a bucket edge get different keys, which is why a
# key miss falls back to the tolerance search.
DESCRIPTOR_DIGITS = 8
assert 10 ** -(DESCRIPTOR_DIGITS - 1) <= REL_TOL


@dataclass(frozen=True)
class PartRecord:
    fingerprint_id: str
    descriptors: Descriptors  # geometry only; material is on AssemblyNode
    source_ref: str  # hash of the stored BREP geometry


@dataclass(frozen=True)
class AssemblyNode:
    instance_id: int  # stable within one commit only
    part_ref: str | None  # fingerprint_id of the PartRecord; None for subassemblies
    name: str
    transform: tuple[tuple[float, ...], ...]  # 4x4, relative to parent, raw floats in mm
    parent: int | None
    children: tuple[int, ...]
    material: str | None
    has_density: bool  # the file gives a density for the material
    # Rigid 4x4 placing the PartRecord's canonical (principal) frame in this
    # instance's own definition coordinates; its translation is the
    # centroid. None for subassemblies. A PartRecord can be shared by
    # exports that drew the part along different axes, so the part's world
    # pose is world transform @ this frame, never anything taken from the
    # shared PartRecord.
    frame: tuple[tuple[float, ...], ...] | None


@dataclass(frozen=True)
class Tree:
    hash: str
    nodes: tuple[AssemblyNode, ...]  # depth-first, indexed by instance_id
    roots: tuple[int, ...]


@dataclass(frozen=True)
class ChangeRecord:
    """One changed attribute of one instance (D6); diff output, never stored."""

    # added | removed | moved | geometry_changed | renamed | material_changed | restructured | ambiguous
    kind: str
    before_ref: int | None  # instance_id in the first commit
    after_ref: int | None  # instance_id in the second commit
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Commit:
    id: str
    tree: str
    parents: tuple[str, ...]
    author: str
    timestamp: str  # ISO 8601, UTC
    message: str


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- PartRecord ---------------------------------------------------------


def descriptors_to_json(d: Descriptors) -> dict:
    return {f.name: _plain(getattr(d, f.name)) for f in fields(d)}


def descriptors_from_json(data: dict) -> Descriptors:
    return Descriptors(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})


def fingerprint(d: Descriptors) -> str:
    """PartRecord key: hash of the quantized geometry descriptors."""
    payload = {name: _quantize(getattr(d, name)) for name in GEOMETRY_FIELDS}
    return sha256(canonical_json({"type": "part", "descriptors": payload}))


def part_to_json(p: PartRecord) -> dict:
    return {
        "type": "part",
        "fingerprint_id": p.fingerprint_id,
        "descriptors": descriptors_to_json(p.descriptors),
        "source_ref": p.source_ref,
    }


def part_from_json(data: dict) -> PartRecord:
    return PartRecord(data["fingerprint_id"], descriptors_from_json(data["descriptors"]), data["source_ref"])


# --- Tree nodes ---------------------------------------------------------
#
# A node object holds one instance and the hashes of its children. Its
# address is the Merkle hash below, so a whole subtree is identified by its
# root's hash. Child hashes are sorted, so the order an exporter writes
# components in does not change the hash.


def node_hash(
    part_ref: str | None,
    name: str,
    transform,
    material: str | None,
    has_density: bool,
    frame,
    child_hashes: list[str],
) -> str:
    payload = {
        "type": "node",
        "part_ref": part_ref,
        "name": name,
        "transform": quantize_transform(transform),
        "material": material,
        "has_density": has_density,
        "frame": None if frame is None else quantize_transform(frame),
        "children": sorted(child_hashes),
    }
    return sha256(canonical_json(payload))


def node_to_json(part_ref, name, transform, material, has_density, frame, child_hashes: list[str]) -> dict:
    return {
        "type": "node",
        "part_ref": part_ref,
        "name": name,
        "transform": [[float(v) for v in row] for row in transform],
        "material": material,
        "has_density": has_density,
        "frame": None if frame is None else [[float(v) for v in row] for row in frame],
        "children": sorted(child_hashes),
    }


def tree_hash(root_hashes: list[str]) -> str:
    return sha256(canonical_json(tree_to_json(root_hashes)))


def tree_to_json(root_hashes: list[str]) -> dict:
    return {"type": "tree", "roots": sorted(root_hashes)}


def quantize_transform(transform) -> list[list[int]]:
    """The 3x4 affine part as integer multiples of the quanta."""
    out = []
    for row in list(transform)[:3]:
        rotation = [round(float(v) / ROTATION_QUANTUM) for v in list(row)[:3]]
        out.append(rotation + [round(float(row[3]) / TRANSLATION_QUANTUM_MM)])
    return out


# --- Commit -------------------------------------------------------------


def commit_to_json(tree: str, parents: list[str], author: str, timestamp: str, message: str) -> dict:
    return {
        "type": "commit",
        "tree": tree,
        "parents": list(parents),
        "author": author,
        "timestamp": timestamp,
        "message": message,
    }


def commit_from_json(commit_id: str, data: dict) -> Commit:
    return Commit(
        commit_id, data["tree"], tuple(data["parents"]), data["author"], data["timestamp"], data["message"]
    )


# --- helpers ------------------------------------------------------------


def _quantize(value):
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, tuple):
        return [_quantize(v) for v in value]
    if abs(value) < ABS_TOL / 2:
        return "0"
    return format(value, f".{DESCRIPTOR_DIGITS - 1}e")


def _plain(value):
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return value + 0.0  # turns -0.0 into 0.0
    return value
