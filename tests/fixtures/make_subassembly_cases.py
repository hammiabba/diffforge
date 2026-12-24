"""Generate STEP assemblies for the subassembly roll-up tests (D4).

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_subassembly_cases

A plate with two bolts and a motor_mount subassembly (bracket + motor),
turned about Z so that moves inside the mount are not along world axes.
Each variant changes one thing. Outputs are committed; tests import the
constants below, so expected changes come from the numbers that built
the files.
"""

from pathlib import Path

import cadquery as cq

from fixtures.make_drive_plate import export

HERE = Path(__file__).parent

FILES = {
    "base": HERE / "sub_base.step",
    "mount_moved": HERE / "sub_mount_moved.step",
    "mount_and_bracket_moved": HERE / "sub_mount_and_bracket_moved.step",
    "bracket_moved": HERE / "sub_bracket_moved.step",
    "flattened": HERE / "sub_flattened.step",
    "wrapped": HERE / "sub_wrapped.step",
    # Written last, so the files above keep their bytes (OCC numbers
    # occurrences per process, in write order).
    "mount_moved_other": HERE / "sub_mount_moved_other.step",
    "mount_removed": HERE / "sub_mount_removed.step",
    "mount_renamed": HERE / "sub_mount_renamed.step",
    "mount_renamed_other": HERE / "sub_mount_renamed_other.step",
    "mount_renamed_bracket_moved": HERE / "sub_mount_renamed_bracket_moved.step",
}

ROOT = "rig"
MOUNT = "motor_mount"
MOUNT_PARTS = ["bracket", "motor"]
MOUNT_RENAMED = "drive_mount"
MOUNT_RENAMED_OTHER = "motor_carrier"
# Holds only the mount, so it and the mount hold the same parts.
WRAPPER = "mount_carrier"

MOUNT_AT = (20, 0, 4)
MOUNT_TURN_DEG = 30  # about Z
MOUNT_MOVE = (0, 12, 0)  # world mm
MOUNT_MOVE_OTHER = (0, 0, 7)  # world mm, a different move of the same mount

BRACKET_AT = (0, 0, 25)  # in the mount's frame
BRACKET_MOVE = (3, 0, 0)  # in the mount's frame
MOTOR_AT = (0, -5, 35)  # in the mount's frame, turned 90 deg about X

BOLT_POSITIONS = {"bolt_1": (50, 30, -12), "bolt_2": (-50, -30, -12)}


def _add(xs, ys):
    return tuple(x + y for x, y in zip(xs, ys))


def build(variant: str) -> cq.Assembly:
    mount_at = _add(MOUNT_AT, MOUNT_MOVE) if variant in ("mount_moved", "mount_and_bracket_moved") else MOUNT_AT
    if variant == "mount_moved_other":
        mount_at = _add(MOUNT_AT, MOUNT_MOVE_OTHER)
    bracket_moved = variant in ("mount_and_bracket_moved", "bracket_moved", "mount_renamed_bracket_moved")
    bracket_at = _add(BRACKET_AT, BRACKET_MOVE) if bracket_moved else BRACKET_AT
    mount_name = MOUNT
    if variant in ("mount_renamed", "mount_renamed_bracket_moved"):
        mount_name = MOUNT_RENAMED
    if variant == "mount_renamed_other":
        mount_name = MOUNT_RENAMED_OTHER

    mount_loc = cq.Location(mount_at, (0, 0, 1), MOUNT_TURN_DEG)
    bracket_loc = cq.Location(bracket_at)
    motor_loc = cq.Location(MOTOR_AT, (1, 0, 0), 90)
    bracket = cq.Workplane().box(40, 10, 50)
    motor = cq.Workplane().circle(15).extrude(40)
    steel = cq.Material("steel")

    assembly = cq.Assembly(name=ROOT).add(cq.Workplane().box(120, 80, 8), name="base_plate")
    bolt = cq.Workplane().circle(3).extrude(16).faces(">Z").workplane().circle(5).extrude(4)
    for name, position in BOLT_POSITIONS.items():
        assembly.add(bolt, name=name, loc=cq.Location(position))

    if variant == "flattened":
        # The same parts at the same world placements, with no subassembly:
        # what another exporter might write for the base.
        assembly.add(bracket, name="bracket", loc=mount_loc * bracket_loc)
        assembly.add(motor, name="motor", loc=mount_loc * motor_loc, material=steel)
    elif variant != "mount_removed":  # that variant drops the mount and both its parts
        mount = (
            cq.Assembly(name=mount_name)
            .add(bracket, name="bracket", loc=bracket_loc)
            .add(motor, name="motor", loc=motor_loc, material=steel)
        )
        if variant == "wrapped":
            # The same mount at the same world placement, one level deeper.
            assembly.add(cq.Assembly(name=WRAPPER).add(mount, name=MOUNT), name=WRAPPER, loc=mount_loc)
        else:
            assembly.add(mount, name=mount_name, loc=mount_loc)
    return assembly


def main() -> None:
    for variant, path in FILES.items():
        export(build(variant), path, "MM")
    print("wrote", ", ".join(p.name for p in FILES.values()))


if __name__ == "__main__":
    main()
