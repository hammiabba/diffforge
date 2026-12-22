"""Generate STEP assemblies for the diff tests: a base, one-change variants, and the demo pair.

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_diff_cases

Outputs are committed. Tests import the constants below, so expected
changes come from the same numbers that built the files.
"""

from pathlib import Path

import cadquery as cq

from fixtures.make_drive_plate import export
from fixtures.make_parts import l_bracket

HERE = Path(__file__).parent

FILES = {
    "base": HERE / "diff_base.step",
    "moved_reshaped": HERE / "diff_moved_reshaped.step",
    "rotated": HERE / "diff_rotated.step",
    "spun": HERE / "diff_spun.step",
    "material_swapped": HERE / "diff_material_swapped.step",
    "bolt_names_swapped": HERE / "diff_bolt_names_swapped.step",
    "demo_a": HERE / "demo_a.step",
    "demo_b": HERE / "demo_b.step",
}

# --- one-change variants of the base --------------------------------------

BOLT_POSITIONS = {
    "bolt_1": (60, 35, -12),
    "bolt_2": (-60, 35, -12),
    "bolt_3": (-60, -35, -12),
    "bolt_4": (60, -35, -12),
}
# Names swapped between bolts that stay where they are. Key: name in the
# base; value: name of the bolt at the same place after.
BOLT_NAME_SWAP = {"bolt_1": "bolt_2", "bolt_2": "bolt_1", "bolt_3": "bolt_4", "bolt_4": "bolt_3"}

BRACKET_AT = (20, 0, 4)
BRACKET_TURN_DEG = 30  # about Z, through the bracket's own centroid

SPACER_AT = (-30, 10, 4)
SPACER_SPIN_DEG = 40  # about the spacer's own axis

BLOCK_AT = (-40, -30, 9)
BLOCK_MOVE = (10, 0, 0)
BLOCK_SIZE = (20, 12, 10)
BLOCK_RESHAPED = (20, 12, 14)

PLATE_MATERIAL = "steel"
PLATE_MATERIAL_SWAPPED = "aluminium"


def _bolt() -> cq.Workplane:
    return cq.Workplane().circle(3).extrude(16).faces(">Z").workplane().circle(5).extrude(4)


def build(variant: str) -> cq.Assembly:
    assembly = cq.Assembly(name="diff_plate")
    material = PLATE_MATERIAL_SWAPPED if variant == "material_swapped" else PLATE_MATERIAL
    assembly.add(cq.Workplane().box(160, 100, 8), name="plate", material=cq.Material(material))

    bolt = _bolt()  # one object, so all bolts share one definition
    for name, position in BOLT_POSITIONS.items():
        written = BOLT_NAME_SWAP[name] if variant == "bolt_names_swapped" else name
        assembly.add(bolt, name=written, loc=cq.Location(position))

    bracket = l_bracket()
    location = cq.Location(BRACKET_AT)
    if variant == "rotated":
        c = bracket.Center()  # centre of mass in the bracket's own frame
        location = (
            cq.Location(BRACKET_AT)
            * cq.Location((c.x, c.y, c.z))
            * cq.Location((0, 0, 0), (0, 0, 1), BRACKET_TURN_DEG)
            * cq.Location((-c.x, -c.y, -c.z))
        )
    assembly.add(cq.Workplane().add(bracket), name="bracket", loc=location)

    spacer_location = cq.Location(SPACER_AT)
    if variant == "spun":
        spacer_location = spacer_location * cq.Location((0, 0, 0), (0, 0, 1), SPACER_SPIN_DEG)
    assembly.add(cq.Workplane().circle(5).extrude(20), name="spacer", loc=spacer_location)

    size, position = BLOCK_SIZE, BLOCK_AT
    if variant == "moved_reshaped":
        size = BLOCK_RESHAPED
        position = tuple(p + d for p, d in zip(BLOCK_AT, BLOCK_MOVE))
    assembly.add(cq.Workplane().box(*size), name="block", loc=cq.Location(position))
    return assembly


# --- the spec's ground-truth demo pair --------------------------------------
#
# hole 6 -> 8 mm, bolt moved 5 mm, washer removed, nut added, all parts
# renamed.

DEMO_HOLE_BEFORE, DEMO_HOLE_AFTER = 6.0, 8.0  # diameters, mm
DEMO_BOLT_AT = (20, 0, 7)
DEMO_BOLT_MOVE = (5, 0, 0)
DEMO_NUT_AT = (-45, 15, 5)
# Name in demo_a -> name in demo_b, for the parts present in both.
DEMO_RENAMES = {"base": "base_block", "mount_plate": "plate", "bolt": "bolt_m5"}


def build_demo(after: bool) -> cq.Assembly:
    def name(old: str) -> str:
        return DEMO_RENAMES[old] if after else old

    assembly = cq.Assembly(name="demo")
    assembly.add(cq.Workplane().box(120, 60, 10), name=name("base"))

    hole = DEMO_HOLE_AFTER if after else DEMO_HOLE_BEFORE
    plate = cq.Workplane().box(60, 40, 8).faces(">Z").workplane().center(-10, 0).hole(hole)
    assembly.add(plate, name=name("mount_plate"), loc=cq.Location((30, 0, 9)))

    bolt = cq.Workplane().circle(2.5).extrude(20).faces(">Z").workplane().circle(4.5).extrude(3)
    position = DEMO_BOLT_AT
    if after:
        position = tuple(p + d for p, d in zip(DEMO_BOLT_AT, DEMO_BOLT_MOVE))
    assembly.add(bolt, name=name("bolt"), loc=cq.Location(position))

    if after:
        nut = cq.Workplane().polygon(6, 9.2).extrude(4).faces(">Z").workplane().hole(5)
        assembly.add(nut, name="nut", loc=cq.Location(DEMO_NUT_AT))
    else:
        washer = cq.Workplane().circle(5).circle(2.7).extrude(1)
        assembly.add(washer, name="washer", loc=cq.Location((20, 0, 13)))
    return assembly


def main() -> None:
    for variant, path in FILES.items():
        if variant.startswith("demo_"):
            export(build_demo(after=variant == "demo_b"), path, "MM")
        else:
            export(build(variant), path, "MM")
    print("wrote", ", ".join(p.name for p in FILES.values()))


if __name__ == "__main__":
    main()
