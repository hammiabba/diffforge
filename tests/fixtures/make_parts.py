"""Generate single-part STEP fixtures for the descriptor tests.

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_parts

Outputs are committed. Rerunning this script reproduces them byte for byte
(fixed header, fixed write order); tests/test_fixtures.py checks that.
"""

from pathlib import Path

import cadquery as cq

from fixtures.step_header import write_shape

HERE = Path(__file__).parent

# Rotation for the "rotated copy" fixtures: 45 degrees about an axis that is
# not a principal axis of either part, plus a translation, so neither the
# orientation nor the position of the copy matches the original.
ROTATION_AXIS = (1, 2, 3)
ROTATION_DEG = 45
OFFSET = (7, -3, 11)

FILES = {
    "fusion_rebuild": HERE / "fusion_rebuild.step",
    "fusion_rebuild_rot45": HERE / "fusion_rebuild_rot45.step",
    "l_bracket": HERE / "l_bracket.step",
    "l_bracket_mirror": HERE / "l_bracket_mirror.step",
    "l_bracket_rot45": HERE / "l_bracket_rot45.step",
    "cylinder": HERE / "cylinder.step",
    "weak_chiral_block": HERE / "weak_chiral_block.step",
}


def fusion_rebuild() -> cq.Shape:
    # The Fusion test part is 30 along X and 50 along Y with its corner at
    # the origin. This one is drawn the other way round, 50 along X, and
    # centred, so only principal-frame descriptors can match the two.
    return cq.Workplane().box(50, 30, 10).faces(">Z").workplane().hole(6).val()


def l_bracket() -> cq.Shape:
    # Unequal legs and a hole off-centre along the extrusion, so the part has
    # no mirror symmetry and its mirror image is a different part.
    profile = [(0, 0), (40, 0), (40, 6), (6, 6), (6, 25), (0, 25)]
    body = cq.Workplane("XY").polyline(profile).close().extrude(20)
    hole = cq.Workplane("XZ").center(28, 6).circle(2.5).extrude(10, both=True)
    return body.cut(hole).val()


def cylinder() -> cq.Shape:
    # Two equal principal moments and symmetric along every axis.
    return cq.Workplane().circle(10).extrude(40).val()


def weak_chiral_block() -> cq.Shape:
    # A 60 x 40 x 20 block is symmetric along every axis. A 4 mm cube near
    # one top corner breaks all three mirror planes, but only slightly: every
    # skew lands between 2.5e-3 and 3.9e-3, inside the handedness dead band.
    block = cq.Workplane().box(60, 40, 20)
    bump = cq.Workplane().box(4, 4, 4).translate((20, 10, 12))
    return block.union(bump).val()


def rotated(shape: cq.Shape) -> cq.Shape:
    return shape.rotate(cq.Vector(0, 0, 0), cq.Vector(*ROTATION_AXIS), ROTATION_DEG).translate(OFFSET)


def main() -> None:
    parts = {
        "fusion_rebuild": fusion_rebuild(),
        "fusion_rebuild_rot45": rotated(fusion_rebuild()),
        "l_bracket": l_bracket(),
        "l_bracket_mirror": l_bracket().mirror("YZ"),
        "l_bracket_rot45": rotated(l_bracket()),
        "cylinder": cylinder(),
        "weak_chiral_block": weak_chiral_block(),
    }
    for name, shape in parts.items():
        write_shape(shape, FILES[name])
    print("wrote", ", ".join(p.name for p in FILES.values()))


if __name__ == "__main__":
    main()
