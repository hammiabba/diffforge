"""Plain-text changelog from a diff's ChangeRecords.

One line per record, grouped by kind, with a summary line on top. Every
number carries its unit. Matched parts are named as they are in the
second commit; the renamed section gives the old names. A subassembly
move is one line for the subassembly, and a part that moved inside a
moved subassembly says so ("relative to motor_mount").
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from diffforge.diff import ROTATION_TOL_DEG
from diffforge.match import Leaf, meaningful_name
from diffforge.merge import CONFLICT_WORDS, Conflict
from diffforge.model import ChangeRecord

# Section order and headings.
SECTIONS = [
    ("removed", "Removed"),
    ("added", "Added"),
    ("moved", "Moved"),
    ("geometry_changed", "Geometry changed"),
    ("material_changed", "Material changed"),
    ("renamed", "Renamed"),
    ("restructured", "Restructured"),
    ("ambiguous", "Ambiguous"),
]

AXES = "XYZ"
# A direction counts as along an axis when the other components are this
# small (it is a unit vector).
AXIS_TOL = 1e-6


@dataclass(frozen=True)
class Line:
    """One changelog line and the records it describes (several for one ambiguous tie)."""

    text: str
    records: tuple[ChangeRecord, ...]


@dataclass(frozen=True)
class Section:
    kind: str
    heading: str
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class Changelog:
    summary: str
    sections: tuple[Section, ...]


def changelog(changes: list[ChangeRecord], before: list[Leaf], after: list[Leaf]) -> Changelog:
    """The changelog for `changes`, a diff between the commits whose leaves are `before` and `after`.

    The leaves supply names and volumes, which the records refer to only
    by instance id. Each line keeps its records, so a viewer can point
    from a line to the parts it is about.
    """
    names_before, names_after = _labels(before), _labels(after)
    leaves_before = {leaf.instance_id: leaf for leaf in before}
    raw_before = {leaf.instance_id: leaf.name for leaf in before}
    raw_after = {leaf.instance_id: leaf.name for leaf in after}

    sections = []
    for kind, heading in SECTIONS:
        records = [r for r in changes if r.kind == kind]
        if not records:
            continue
        if kind == "ambiguous":
            section = _ambiguous(records, raw_before, names_before, names_after)
        elif kind == "restructured":
            section = [_restructured(r, raw_after, names_after) for r in records]
        else:
            section = []
            for r in records:
                # Removed parts exist only before; everything else is named as it is after.
                if "subassembly" in r.detail:
                    raw, label = _subassembly_label(r.detail["subassembly"])
                elif kind == "removed":
                    raw, label = raw_before[r.before_ref], names_before[r.before_ref]
                else:
                    raw, label = raw_after[r.after_ref], names_after[r.after_ref]
                section.append((raw, f"{label}: {_describe(r, leaves_before, names_before)}", (r,)))
        # Record order follows instance ids, which come from node hashes and
        # can differ between platforms; sort so the text does not. The full
        # line breaks ties between parts with the same name.
        section.sort(key=lambda entry: entry[:2])
        sections.append(Section(kind, heading, tuple(Line(text, recs) for _, text, recs in section)))
    return Changelog(_summary(changes, before, after), tuple(sections))


def render(changes: list[ChangeRecord], before: list[Leaf], after: list[Leaf]) -> str:
    """The changelog as text: the summary, then one block per section."""
    log = changelog(changes, before, after)
    lines = [log.summary]
    if not changes:
        lines += ["", "No changes."]
    for section in log.sections:
        lines += ["", section.heading, *(f"  {line.text}" for line in section.lines)]
    return "\n".join(lines) + "\n"


def render_conflicts(
    conflicts: list[Conflict], base: list[Leaf], ours: list[Leaf], theirs: list[Leaf], base_names: dict[int, str]
) -> str:
    """The merge conflict report: one block per conflict, each side's change worded as in the changelog.

    `base`, `ours` and `theirs` are the leaves of the three commits;
    base_names names every base instance, subassemblies included.
    """
    labels = {"base": _labels(base), "ours": _labels(ours), "theirs": _labels(theirs)}
    leaves = {"base": {leaf.instance_id: leaf for leaf in base}, "ours": {leaf.instance_id: leaf for leaf in ours}}
    blocks = []
    for c in conflicts:
        if c.kind == "inconsistent":
            # Not a disagreement between the branches: the message says what is wrong.
            blocks.append([f"matching is inconsistent: {c.message}"])
            continue
        lines = [f"{_conflict_label(c, labels, base_names)}: {CONFLICT_WORDS[c.kind]}"]
        for side, records in (("ours", c.ours), ("theirs", c.theirs)):
            if records:
                text = _conflict_side(c.kind, side, records, labels, leaves, base_names)
                lines.append(f"  {side + ':':7} {text}")
        if c.differences:
            # Additions: theirs' part described against ours'.
            text = "; ".join(_describe(r, leaves["ours"], labels["ours"]) for r in c.differences)
            lines.append(f"  theirs differs from ours: {text}")
        blocks.append(lines)
    # Sorted, like the changelog, so the text does not depend on instance-id order.
    blocks.sort()
    heading = f"{_plural(len(conflicts), 'conflict')}; no merge commit written."
    return "\n".join([heading, *("\n".join(["", *(f"  {line}" for line in b)]) for b in blocks)]) + "\n"


def _conflict_label(c: Conflict, labels: dict, base_names: dict[int, str]) -> str:
    if c.kind == "added":
        return labels["ours"][c.ours[0].after_ref]
    if c.kind == "restructured":
        record = (c.ours or c.theirs)[0]
        return ", ".join(sorted(labels["base"][x] for x in record.detail["parts_before"]))
    if c.kind == "ambiguous":
        record = (c.ours or c.theirs)[0]
        if "subassembly" in record.detail:
            return ", ".join(_parent(n) for n in record.detail["subassembly"]["names_before"])
        return ", ".join(labels["base"][x] for x in record.detail["candidates_before"])
    if c.base_ref in labels["base"]:
        return labels["base"][c.base_ref]
    return f"{_parent(base_names[c.base_ref])} (subassembly)"


def _conflict_side(kind: str, side: str, records, labels: dict, leaves: dict, base_names: dict[int, str]) -> str:
    """One side's records in a conflict, as one line of text."""
    if kind == "ambiguous":
        # The records of one conflict list the same candidates: one line.
        ((_, line, _),) = _ambiguous(list(records), base_names, labels["base"], labels[side])
        return line
    if kind == "restructured":
        return "; ".join(_regrouping(r) for r in records)
    if kind == "added":
        return "added"
    if all(r.kind == "removed" for r in records):
        if len(records) == 1:
            return "removed"
        return "removed, with all its parts (" + ", ".join(sorted(labels["base"][r.before_ref] for r in records)) + ")"
    texts = []
    for r in records:
        if r.kind == "renamed":
            texts.append(f"renamed to {r.detail['after']}")
        else:
            texts.append(_describe(r, leaves["base"], labels["base"]))
    return "; ".join(texts)


def _summary(changes: list[ChangeRecord], before: list[Leaf], after: list[Leaf]) -> str:
    # A part is unchanged if no record touches it, including as a
    # candidate of an ambiguous match.
    touched = {r.before_ref for r in changes if r.before_ref is not None}
    for r in changes:
        if r.kind == "ambiguous":
            touched.update(r.detail["candidates_before"])
        if r.kind == "restructured":
            # The refs are the parent subassemblies; the parts are listed.
            touched.update(r.detail["parts_before"])
        if "subassembly" in r.detail and r.kind != "renamed":
            # A subassembly move touches its parts; a new name does not.
            touched.update(r.detail["subassembly"]["parts_before"])
    unchanged = sum(1 for leaf in before if leaf.instance_id not in touched)

    counts = Counter(r.kind for r in changes)
    parts = [f"{unchanged} unchanged"]
    parts += [f"{counts[kind]} {heading.lower()}" for kind, heading in SECTIONS if counts[kind]]
    return f"{_plural(len(before), 'part')} before, {len(after)} after: " + ", ".join(parts)


def _describe(r: ChangeRecord, leaves_before: dict[int, Leaf], names_before: dict[int, str]) -> str:
    if r.kind in ("removed", "added"):
        return r.kind
    if r.kind == "moved":
        return _moved(r.detail)
    if r.kind == "geometry_changed":
        return _geometry(r.detail, leaves_before[r.before_ref])
    if r.kind == "renamed":
        if "subassembly" in r.detail:
            return f"renamed from {_parent(r.detail['before'])}"
        return f"renamed from {names_before[r.before_ref]}"
    if r.kind == "material_changed":
        a, b = r.detail["before"], r.detail["after"]
        # Show density only when it is part of what changed.
        show_density = a["has_density"] != b["has_density"]
        return f"material {_material(a, show_density)} -> {_material(b, show_density)}"
    raise ValueError(f"unknown change kind: {r.kind}")


def _moved(detail: dict) -> str:
    rotation = detail["rotation_deg"]
    turned = rotation is not None and rotation > ROTATION_TOL_DEG
    if detail["direction"] is None:
        # Below the move tolerance: a turn in place.
        text = f"rotated {_number(rotation)} deg in place"
    else:
        text = f"moved {_number(detail['distance_mm'])} mm {_direction(detail['direction'])}"
        if turned:
            text += f", rotated {_number(rotation)} deg"
    if detail.get("relative_to") is not None:
        text += f" relative to {_parent(detail['relative_to']['name'])}"
    if detail["basis"] == "definition_frame":
        text += " (shape also changed; compared by definition frame)"
    elif detail["basis"] == "subassembly_frame":
        text += " (by the subassembly's placement; its parts moved differently)"
    return text


def _subassembly_label(sub: dict) -> tuple[str, str]:
    """(name, line label) for a subassembly record."""
    name = sub["name"] if meaningful_name(sub["name"]) else "unnamed subassembly"
    return sub["name"], f"{name} (subassembly, {_plural(len(sub['parts_after']), 'part')})"


def _direction(direction: tuple[float, float, float]) -> str:
    """'+X' when the move is along an axis, otherwise the unit vector."""
    along = [i for i, v in enumerate(direction) if abs(v) > AXIS_TOL]
    if len(along) == 1:
        (i,) = along
        return ("+" if direction[i] > 0 else "-") + AXES[i]
    return "direction (" + ", ".join(f"{v:.3f}" for v in direction) + ")"


def _geometry(detail: dict, before: Leaf) -> str:
    fields = detail["fields"]
    parts = []
    if "volume" in fields:
        parts.append(_delta("volume", detail["volume_delta"], before.descriptors.volume, "mm³"))
    if "surface_area" in fields:
        parts.append(_delta("area", detail["area_delta"], before.descriptors.surface_area, "mm²"))
    removed, added = detail["cylinder_radii"]["removed"], detail["cylinder_radii"]["added"]
    # Distinct radii only, so "3.0 -> 4.0" is a pairing only when there is
    # exactly one of each; otherwise list them.
    if len(removed) == 1 and len(added) == 1:
        parts.append(f"cylinder radius {_number(removed[0])} -> {_number(added[0])} mm")
    else:
        if removed:
            parts.append(f"cylinder radii removed {_numbers(removed)} mm")
        if added:
            parts.append(f"cylinder radii added {_numbers(added)} mm")
    if "handedness" in fields:
        parts.append("mirrored")
    if not parts:
        # Only shape fields without a single number to show (OBB dims,
        # inertia, centroid offset): name them.
        parts.append("differs in " + ", ".join(f.replace("_", " ") for f in fields))
    return "geometry changed, " + ", ".join(parts)


def _delta(label: str, delta: float, base: float, unit: str) -> str:
    percent = 100 * delta / base
    return f"{label} {_signed(percent)}% ({_signed(delta)} {unit})"


def _material(m: dict, show_density: bool) -> str:
    text = m["name"] or "none"
    if show_density:
        text += " (density given)" if m["has_density"] else " (no density)"
    return text


def _ambiguous(
    records: list[ChangeRecord], raw_before: dict[int, str], names_before: dict[int, str], names_after: dict[int, str]
) -> list[tuple[str, str, tuple[ChangeRecord, ...]]]:
    """(name, line, records) per tie, named by its first candidate before."""
    # Records that share a candidate set describe one tie; print it once.
    groups: dict[tuple, list[ChangeRecord]] = {}
    for r in records:
        groups.setdefault((tuple(r.detail["candidates_before"]), tuple(r.detail["candidates_after"])), []).append(r)
    lines = []
    for (cands_before, cands_after), tie in groups.items():
        r = tie[-1]
        if "subassembly" in r.detail:
            # Subassemblies holding the same parts: the grouping is unclear,
            # the parts themselves are matched.
            sub = r.detail["subassembly"]
            a = ", ".join(_parent(n) for n in sub["names_before"])
            b = ", ".join(_parent(n) for n in sub["names_after"])
            parts = ", ".join(sorted(names_after[i] for i in sub["parts_after"]))
            line = f"subassemblies {a} -> {b} (holding {parts}): cannot tell which is which; not reported as restructured"
            lines.append((sub["names_before"][0] or "", line, tuple(tie)))
            continue
        a = ", ".join(names_before[i] for i in cands_before)
        b = ", ".join(names_after[i] for i in cands_after)
        line = f"{a} -> {b}: cannot tell which is which; not reported as changed"
        lines.append((raw_before[cands_before[0]], line, tuple(tie)))
    return lines


def _restructured(
    r: ChangeRecord, raw_after: dict[int, str], names_after: dict[int, str]
) -> tuple[str, str, tuple[ChangeRecord, ...]]:
    """(first part name, line, records) for one regrouping."""
    parts = sorted(r.detail["parts_after"], key=lambda i: names_after[i])
    names = ", ".join(names_after[i] for i in parts)
    return raw_after[parts[0]], f"{names}: {_regrouping(r)}", (r,)


def _regrouping(r: ChangeRecord) -> str:
    old, new = _parent(r.detail["parent_before"]), _parent(r.detail["parent_after"])
    return f"regrouped from {old} into {new}"


def _parent(name: str | None) -> str:
    if name is None:
        return "the top level"
    return name if meaningful_name(name) else "an unnamed subassembly"


def _labels(leaves: list[Leaf]) -> dict[int, str]:
    """Display name per instance id.

    A name shared by several instances (four "bolt"s) gets the instance id,
    so a line points at one part. Empty and numeric fallback names are
    shown as unnamed.
    """
    counts = Counter(leaf.name for leaf in leaves)
    out = {}
    for leaf in leaves:
        if not meaningful_name(leaf.name):
            out[leaf.instance_id] = f"unnamed #{leaf.instance_id}"
        elif counts[leaf.name] > 1:
            out[leaf.instance_id] = f"{leaf.name} #{leaf.instance_id}"
        else:
            out[leaf.instance_id] = leaf.name
    return out


def _number(x: float, places: int = 3) -> str:
    """At most `places` decimals, at least one: 5.0, 5.25, 0.002."""
    text = f"{x:.{places}f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    if float(text) == 0 and x != 0:
        # Too small for `places` decimals; show it rather than "0.0".
        return f"{x:.2g}"
    return text


def _signed(x: float, places: int = 1) -> str:
    text = _number(x, places)
    return text if text.startswith("-") else "+" + text


def _numbers(values: list[float]) -> str:
    return ", ".join(_number(v) for v in values)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"
