"""Compare world poses of one part, ignoring rotations its symmetry hides.

A part's pose is its world transform times its canonical frame (principal
axes and centroid, see descriptors.canonical_frame). Two poses of the same
part can differ in ways nobody could see:
- An axis whose sign is not strongly fixed may point either way, so the
  frame may be flipped about it. With the third axis re-flipped to keep a
  proper rotation, flipping axis signs s0, s1 (s2 has no effect) changes
  the frame by diag(s0, s1, s0 * s1).
- If two principal moments tie (a cylinder), rotation about the remaining
  axis is undefined; only that axis's direction can be compared.
- If all three tie, orientation is undefined.
"""

from __future__ import annotations

import itertools

import numpy as np

from diffforge.descriptors import EIGEN_GAP_TOL, Descriptors


def rotation_deg(pose_a, pose_b, d: Descriptors) -> float | None:
    """Smallest visible rotation between two poses of a part, in degrees.

    None when the part's orientation is undefined (all moments tied).
    """
    ra, rb = np.asarray(pose_a)[:3, :3], np.asarray(pose_b)[:3, :3]
    eigenvalues = d.inertia_eigenvalues
    tol = EIGEN_GAP_TOL * eigenvalues[2]
    tie_01 = eigenvalues[1] - eigenvalues[0] < tol
    tie_12 = eigenvalues[2] - eigenvalues[1] < tol
    if tie_01 and tie_12:
        return None
    if tie_01 or tie_12:
        axis = 2 if tie_01 else 0  # the only axis whose direction is defined
        u, v = ra[:, axis], rb[:, axis]
        cos = float(u @ v)
        if d.axis_sign_ambiguous[axis]:
            cos = abs(cos)
        return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), cos)))

    relative = ra.T @ rb
    signs = [(1, -1) if ambiguous else (1,) for ambiguous in d.axis_sign_ambiguous[:2]]
    best = 180.0
    for s0, s1 in itertools.product(*signs):
        best = min(best, rotation_angle_deg(relative @ np.diag([s0, s1, s0 * s1])))
    return best


def placement_rotation_deg(placement_a, placement_b) -> float:
    """Rotation between two placements of a definition frame, in degrees.

    No symmetry is discounted: the definition frame is a fixed frame of
    the exported object, not derived from its shape.
    """
    ra, rb = np.asarray(placement_a)[:3, :3], np.asarray(placement_b)[:3, :3]
    return rotation_angle_deg(ra.T @ rb)


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Rotation angle of a 3x3 rotation matrix, in degrees.

    atan2 of sine and cosine instead of arccos of the cosine alone, which
    loses precision near zero, where most comparisons happen.
    """
    cos = (np.trace(rotation) - 1) / 2
    skew = rotation - rotation.T
    sin = np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]]) / 2
    return float(np.degrees(np.arctan2(sin, cos)))
