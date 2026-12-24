"""Generate STEP assemblies for the interference check: bolts in real plate holes.

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_interference_cases

The merge fixtures model no plate holes, so their bolts share volume with
the plate on every branch. Here the plate has clearance holes: a bolt in
its hole overlaps the plate as a box but shares no volume with it. One
branch moves bolt_1 into the empty middle hole, the other fills that
hole, so each branch is clean and only the merge pushes a bolt into
solid plate. bolt_2 sits in its own hole throughout; a third variant
only renames it, for a merge that leaves every bolt in its hole. Outputs
are committed; tests import the constants below.
"""

from pathlib import Path

import cadquery as cq

from fixtures.make_drive_plate import export

HERE = Path(__file__).parent

ROOT = "hole_rig"
PLATE = "plate"
PLATE_SIZE = (120, 60, 8)  # centred on the origin, so the top face is at z = 4
# Off centre along X, so the plate keeps a fixed principal frame with or
# without the middle hole.
HOLES = {"left": (-40, 0), "middle": (0, 0), "right": (30, 0)}
HOLE_RADIUS = 3.5
SHAFT_RADIUS = 3.0  # 0.5 mm clearance in the hole
HEAD_RADIUS = 5.0

BOLTS = {"bolt_1": "left", "bolt_2": "right"}
MOVED_TO = "middle"  # where bolt_moved puts bolt_1
BOLT_2_RENAMED = "bolt_right"

VARIANTS = {
    "base": set(),
    "bolt_moved": {"bolt_moved"},
    "hole_filled": {"hole_filled"},
    "bolt_renamed": {"bolt_renamed"},
}

FILES = {name: HERE / f"interference_{name}.step" for name in VARIANTS}


def _bolt() -> cq.Workplane:
    # Shaft from z=0 to 16, head on top; at z=-12 the head sits on the plate.
    return cq.Workplane().circle(SHAFT_RADIUS).extrude(16).faces(">Z").workplane().circle(HEAD_RADIUS).extrude(4)


def build(changes: set[str]) -> cq.Assembly:
    assembly = cq.Assembly(name=ROOT)
    holes = [xy for name, xy in HOLES.items() if not (name == MOVED_TO and "hole_filled" in changes)]
    plate = cq.Workplane().box(*PLATE_SIZE).faces(">Z").workplane(centerOption="CenterOfBoundBox")
    plate = plate.pushPoints(holes).hole(2 * HOLE_RADIUS)
    assembly.add(plate, name=PLATE)

    bolt = _bolt()  # one object, so both bolts share one definition
    for name, hole in BOLTS.items():
        if name == "bolt_1" and "bolt_moved" in changes:
            hole = MOVED_TO
        if name == "bolt_2" and "bolt_renamed" in changes:
            name = BOLT_2_RENAMED
        x, y = HOLES[hole]
        assembly.add(bolt, name=name, loc=cq.Location((x, y, -12)))
    return assembly


def main() -> None:
    for name, path in FILES.items():
        export(build(VARIANTS[name]), path, "MM")
    print("wrote", ", ".join(p.name for p in FILES.values()))


if __name__ == "__main__":
    main()
