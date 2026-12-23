"""Manifest and content-addressed store (spec step 4)."""

import dataclasses
import stat
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest
from fixtures.make_drive_plate import BOLTS, INCH_FILE, MM_FILE
from fixtures.make_parts import FILES
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from diffforge import model
from diffforge.descriptors import mismatches
from diffforge.ingest import load_assembly
from diffforge.store import Repo

AUTHOR = "Test Author <test@example.com>"
FUSION_PART = Path(__file__).parent / "fixtures" / "test-part-fusion.step"


class FixedClock:
    """Starts at a fixed time and ticks one second per commit."""

    def __init__(self):
        self.now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author=AUTHOR, clock=FixedClock())


def _objects(repo: Repo) -> dict:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in repo.objects.iterdir()}


def test_same_file_twice_same_tree_new_commit_id(repo):
    first = repo.commit(MM_FILE, "first")
    second = repo.commit(MM_FILE, "second")
    assert second.tree == first.tree
    assert second.id != first.id
    assert second.parents == (first.id,)


def test_revert_reuses_tree_hash_under_new_id(repo):
    a = repo.commit(MM_FILE, "A")
    b = repo.commit(FILES["l_bracket"], "B")
    reverted = repo.commit(MM_FILE, "back to A")
    assert b.tree != a.tree
    assert reverted.tree == a.tree
    assert reverted.id not in {a.id, b.id}


def test_commit_id_is_reproducible_from_its_fields(tmp_path):
    ids = [
        Repo.init(tmp_path / name, author=AUTHOR, clock=FixedClock()).commit(MM_FILE, "same").id
        for name in ("one", "two")
    ]
    assert ids[0] == ids[1]


def test_identical_bolts_share_one_part_record(repo):
    tree = repo.read_tree(repo.commit(MM_FILE, "drive plate").tree)
    bolts = [n for n in tree.nodes if n.name in BOLTS]
    assert len(bolts) == 4
    assert len({b.part_ref for b in bolts}) == 1
    # plate, bolt, bracket, motor
    assert len(repo.parts()) == 4


def test_tree_round_trips_names_structure_and_raw_transforms(repo):
    assembly = load_assembly(MM_FILE)
    tree = repo.read_tree(repo.commit(MM_FILE, "drive plate").tree)
    assert len(tree.nodes) == len(assembly.instances)
    for instance in assembly.instances:
        (node,) = [n for n in tree.nodes if n.name == instance.name]
        # Raw, not quantized: exactly the loader's floats.
        assert node.transform == tuple(tuple(row) for row in instance.transform.tolist())
        assert (node.material, node.has_density) == (instance.material, instance.has_density)
        assert (node.frame is None) == (not instance.is_leaf)
        parent = None if node.parent is None else tree.nodes[node.parent].name
        expected_parent = None if instance.parent is None else assembly.instances[instance.parent].name
        assert parent == expected_parent
        assert (node.part_ref is None) == (not instance.is_leaf)


def test_shared_part_record_keeps_each_exports_frame(repo):
    # The Fusion part has its corner at the origin and runs 50 mm along Y;
    # the rebuild is centred and runs 50 mm along X. One PartRecord, two
    # different canonical frames in their own coordinates.
    fusion = repo.read_tree(repo.commit(FUSION_PART, "fusion").tree).nodes[0]
    rebuild = repo.read_tree(repo.commit(FILES["fusion_rebuild"], "rebuild").tree).nodes[0]
    assert fusion.part_ref == rebuild.part_ref
    assert [row[3] for row in fusion.frame[:3]] == pytest.approx([15, 25, 5], abs=1e-9)
    assert [row[3] for row in rebuild.frame[:3]] == pytest.approx([0, 0, 0], abs=1e-9)
    # Principal axis 1 (the 50 mm direction) is +-Y in one and +-X in the other.
    assert abs(fusion.frame[1][0]) == pytest.approx(1.0)
    assert abs(rebuild.frame[0][0]) == pytest.approx(1.0)


def test_inch_export_after_mm_adds_no_part_records(repo):
    repo.commit(MM_FILE, "mm")
    before = {p.fingerprint_id for p in repo.parts()}
    repo.commit(INCH_FILE, "inch")
    assert {p.fingerprint_id for p in repo.parts()} == before


def test_reordered_children_keep_the_tree_hash(repo):
    assembly = load_assembly(MM_FILE)
    first = repo.commit_assembly(assembly, "export order")
    for instance in assembly.instances:
        instance.children.reverse()
    second = repo.commit_assembly(assembly, "reversed order")
    assert second.tree == first.tree


def test_changed_transform_changes_the_tree_hash(repo):
    assembly = load_assembly(MM_FILE)
    first = repo.commit_assembly(assembly, "original")
    assembly.by_name("bolt_1")[0].transform[0, 3] += 0.01
    second = repo.commit_assembly(assembly, "bolt moved 0.01 mm")
    assert second.tree != first.tree


def test_write_tree_of_a_read_tree_gives_the_same_hash(repo):
    commit = repo.commit(MM_FILE, "drive plate")
    tree = repo.read_tree(commit.tree)
    objects = _objects(repo)
    assert repo.write_tree(tree.nodes, tree.roots) == commit.tree
    assert _objects(repo) == objects  # every object already existed


def test_write_tree_stores_a_changed_tree_that_reads_back(repo):
    tree = repo.read_tree(repo.commit(MM_FILE, "drive plate").tree)
    (bolt,) = [n for n in tree.nodes if n.name == "bolt_1"]
    moved = [list(row) for row in bolt.transform]
    moved[0][3] += 5.0
    nodes = list(tree.nodes)
    nodes[bolt.instance_id] = dataclasses.replace(bolt, transform=tuple(tuple(row) for row in moved))

    written = repo.write_tree(nodes, tree.roots)
    assert written != tree.hash
    (read_back,) = [n for n in repo.read_tree(written).nodes if n.name == "bolt_1"]
    assert read_back.transform == tuple(tuple(row) for row in moved)
    assert read_back.part_ref == bolt.part_ref


def test_write_tree_refuses_an_unknown_part_ref(repo):
    tree = repo.read_tree(repo.commit(MM_FILE, "drive plate").tree)
    leaf = next(n for n in tree.nodes if n.part_ref is not None)
    nodes = list(tree.nodes)
    nodes[leaf.instance_id] = dataclasses.replace(leaf, part_ref="0" * 64)
    with pytest.raises(KeyError, match="no part record"):
        repo.write_tree(nodes, tree.roots)


def test_stored_brep_reloads_with_same_volume(repo):
    repo.commit(MM_FILE, "drive plate")
    for record in repo.parts():
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(repo.read_shape(record.source_ref), props)
        assert props.Mass() == pytest.approx(record.descriptors.volume, rel=1e-9)


def test_committing_never_mutates_existing_objects(repo):
    repo.commit(MM_FILE, "first")
    before = _objects(repo)
    repo.commit(INCH_FILE, "inch")
    repo.commit(FILES["l_bracket"], "other part")
    repo.commit(MM_FILE, "first again")
    after = _objects(repo)
    for name, content in before.items():
        assert after[name] == content, name
    for path in repo.objects.iterdir():
        assert not path.stat().st_mode & stat.S_IWUSR, path.name


def test_key_miss_falls_back_to_tolerance_match(repo):
    repo.commit(MM_FILE, "drive plate")
    stored = repo.parts()[0]
    # 5e-7 relative: inside REL_TOL, but enough to change the 8th digit.
    nudged = dataclasses.replace(stored.descriptors, volume=stored.descriptors.volume * (1 + 5e-7))
    assert model.fingerprint(nudged) != stored.fingerprint_id
    assert mismatches(nudged, stored.descriptors) == []
    assert repo._find_matching_part(nudged) == stored.fingerprint_id


def test_same_geometry_in_two_materials_is_one_part_record(repo):
    assembly = load_assembly(MM_FILE)
    steel = repo.commit_assembly(assembly, "steel motor")
    parts = {p.fingerprint_id for p in repo.parts()}
    assembly.by_name("motor")[0].material = "aluminium"
    aluminium = repo.commit_assembly(assembly, "aluminium motor")

    assert {p.fingerprint_id for p in repo.parts()} == parts
    # Material is on the node, so it still changes the tree hash.
    assert aluminium.tree != steel.tree
    motors = [[n for n in repo.read_tree(c.tree).nodes if n.name == "motor"][0] for c in (steel, aluminium)]
    assert [m.material for m in motors] == ["steel", "aluminium"]
    assert motors[0].part_ref == motors[1].part_ref


def test_log_and_read_commit(repo):
    first = repo.commit(MM_FILE, "first")
    second = repo.commit(FILES["l_bracket"], "second")
    assert [c.id for c in repo.log()] == [second.id, first.id]
    assert repo.read_commit(first.id) == first
    assert first.author == AUTHOR
    assert first.timestamp == "2026-12-22T12:00:01+00:00"


def test_reopening_a_repo_sees_its_history(repo, tmp_path):
    commit = repo.commit(MM_FILE, "first")
    assert Repo(tmp_path, author=AUTHOR).head() == commit.id


def test_init_refuses_an_existing_repo(repo, tmp_path):
    with pytest.raises(FileExistsError):
        Repo.init(tmp_path)


def test_open_refuses_a_plain_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        Repo(tmp_path / "nothing")


# --- commit id prefixes -----------------------------------------------------


def test_resolve_accepts_a_full_id_or_a_unique_prefix(repo):
    commit = repo.commit(FILES["cylinder"], "one")
    assert repo.resolve(commit.id) == commit.id
    assert repo.resolve(commit.id[:7]) == commit.id
    assert repo.resolve(commit.id[:7].upper()) == commit.id


def test_resolve_ignores_objects_that_are_not_commits(repo):
    commit = repo.commit(FILES["cylinder"], "one")
    with pytest.raises(KeyError):
        repo.resolve(commit.tree)


def test_resolve_rejects_an_unknown_prefix(repo):
    commit = repo.commit(FILES["cylinder"], "one")
    other = "0" if commit.id[0] != "0" else "1"
    with pytest.raises(KeyError):
        repo.resolve(other)


def test_resolve_rejects_ambiguous_and_malformed_prefixes(repo):
    # Among 17 commits, two must share a first hex digit.
    first_digits: dict[str, str] = {}
    while True:
        commit = repo.commit(FILES["cylinder"], "again")
        if commit.id[0] in first_digits:
            break
        first_digits[commit.id[0]] = commit.id
    with pytest.raises(ValueError, match="ambiguous"):
        repo.resolve(commit.id[0])
    for bad in ("", "*", "../x", "xyz"):
        with pytest.raises(ValueError):
            repo.resolve(bad)
