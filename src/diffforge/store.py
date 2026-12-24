"""Content-addressed repository for assembly commits.

Layout under <path>/.diffforge/:
    objects/<hash>.json   commits, trees, nodes, part records
    objects/<hash>.brep   part geometry (BRepTools ASCII)
    refs/heads/<name>     id of the latest commit on branch <name>
    HEAD                  "ref: refs/heads/<name>", the current branch

A new repository is on branch main, which has no commits (and no ref
file) until the first commit.

Objects are written once and never modified: a write to an address that
already exists is skipped, and object files are made read-only. For an
object addressed by a quantized hash (part records, nodes), the first
version written is the one kept, so float noise below the quantum in a
later commit is dropped by design.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from OCP.BRep import BRep_Builder
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape
from OCP.TopTools import TopTools_FormatVersion

from diffforge import model
from diffforge.descriptors import Descriptors, describe_with_frame, mismatches
from diffforge.ingest import Assembly, Instance, load_assembly
from diffforge.model import AssemblyNode, Commit, PartRecord, Tree

DIR = ".diffforge"
HEADS = "refs/heads"
DEFAULT_BRANCH = "main"
BRANCH_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Repo:
    def __init__(
        self,
        path: str | Path,
        author: str | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ):
        """Open an existing repository.

        author defaults to "name <email>" from git config. clock returns the
        commit time; tests pass a fixed clock so commit ids are reproducible.
        """
        self.root = Path(path) / DIR
        if not (self.root / "HEAD").is_file():
            raise FileNotFoundError(f"not a diffforge repository: {path}")
        self.objects = self.root / "objects"
        self._author = author
        self._clock = clock

    @classmethod
    def init(cls, path: str | Path, **kwargs) -> Repo:
        root = Path(path) / DIR
        if root.exists():
            raise FileExistsError(f"repository already exists: {root}")
        (root / "objects").mkdir(parents=True)
        (root / "refs" / "heads").mkdir(parents=True)
        (root / "HEAD").write_text(f"ref: {HEADS}/{DEFAULT_BRANCH}\n")
        return cls(path, **kwargs)

    # --- commit ------------------------------------------------------------

    def commit(self, step_path: str | Path, message: str) -> Commit:
        return self.commit_assembly(load_assembly(step_path), message)

    def commit_assembly(self, assembly: Assembly, message: str) -> Commit:
        # Identical instances share one definition; describe it once.
        parts_by_definition: dict[str, tuple[str, list[float]]] = {}
        tree = self._write_tree_object([self._write_node(assembly, i, parts_by_definition) for i in assembly.roots])

        head = self.head()
        commit = self._write_commit(tree, [head] if head else [], message)
        self._set_ref(f"{HEADS}/{self.current_branch()}", commit.id)
        return commit

    def commit_merge(self, tree: str, other: str, message: str) -> Commit:
        """Commit a stored tree with two parents, the current tip first, and advance the branch.

        First parent first, so log() keeps following the branch that was
        merged into.
        """
        head = self.head()
        if head is None:
            raise ValueError(f"branch {self.current_branch()} has no commits yet")
        other = self.resolve(other)
        if not self._path(tree, "json").exists() or self._read_json(tree)["type"] != "tree":
            raise KeyError(f"no tree {tree}")
        commit = self._write_commit(tree, [head, other], message)
        self._set_ref(f"{HEADS}/{self.current_branch()}", commit.id)
        return commit

    def fast_forward(self, rev: str) -> str:
        """Move the current branch forward to `rev` and return its commit id.

        Refused unless the current tip is an ancestor of `rev`, so no
        commit on the branch is ever dropped.
        """
        target = self.resolve(rev)
        head = self.head()
        if head is None or head not in self._ancestors([target]):
            raise ValueError(f"cannot fast-forward {self.current_branch()} to {rev}: its tip is not an ancestor")
        self._set_ref(f"{HEADS}/{self.current_branch()}", target)
        return target

    def _write_commit(self, tree: str, parents: list[str], message: str) -> Commit:
        data = model.commit_to_json(
            tree=tree,
            parents=parents,
            author=self._author or _git_author(self.root.parent),
            timestamp=self._clock().astimezone(timezone.utc).isoformat(),
            message=message,
        )
        commit_id = model.sha256(model.canonical_json(data))
        self._write_json(commit_id, data)
        return model.commit_from_json(commit_id, data)

    def _write_node(self, assembly: Assembly, instance_id: int, parts_by_definition: dict) -> str:
        instance = assembly.instances[instance_id]
        children = [self._write_node(assembly, c, parts_by_definition) for c in instance.children]
        part_ref, frame = None, None
        if instance.is_leaf:
            if instance.definition not in parts_by_definition:
                descriptors, own_frame = describe_with_frame(instance.shape)
                part_ref = self._store_part(instance, descriptors)
                parts_by_definition[instance.definition] = (part_ref, own_frame.tolist())
            part_ref, frame = parts_by_definition[instance.definition]

        transform = instance.transform.tolist()
        return self._write_node_object(part_ref, instance.name, transform, instance.material, instance.has_density, frame, children)

    def write_tree(self, nodes: Sequence[AssemblyNode], roots: Sequence[int]) -> str:
        """Store a tree built in memory and return its hash.

        `nodes` is indexed by instance_id and children refer to those ids;
        ids need not be depth-first. Every part_ref must name a stored
        PartRecord. This is how a merge records a tree that no STEP file
        produced.
        """

        def write(instance_id: int) -> str:
            node = nodes[instance_id]
            if node.part_ref is not None and not self._path(node.part_ref, "json").exists():
                raise KeyError(f"no part record {node.part_ref}")
            children = [write(c) for c in node.children]
            return self._write_node_object(
                node.part_ref, node.name, node.transform, node.material, node.has_density, node.frame, children
            )

        return self._write_tree_object([write(r) for r in roots])

    def _write_node_object(self, part_ref, name, transform, material, has_density, frame, child_hashes) -> str:
        node = (part_ref, name, transform, material, has_density, frame, child_hashes)
        address = model.node_hash(*node)
        self._write_json(address, model.node_to_json(*node))
        return address

    def _write_tree_object(self, root_hashes: list[str]) -> str:
        tree = model.tree_hash(root_hashes)
        self._write_json(tree, model.tree_to_json(root_hashes))
        return tree

    def _store_part(self, instance: Instance, descriptors: Descriptors) -> str:
        """Return the fingerprint_id of an existing matching PartRecord, or write a new one."""
        key = model.fingerprint(descriptors)
        if self._path(key, "json").exists():
            return key
        existing = self._find_matching_part(descriptors)
        if existing is not None:
            return existing

        source_ref = self._write_brep(instance.shape)
        record = PartRecord(key, descriptors, source_ref)
        self._write_json(key, model.part_to_json(record))
        return key

    def _find_matching_part(self, d: Descriptors) -> str | None:
        # Hash keys miss when a value sits on a bucket edge, so fall back to
        # tolerance comparison before deciding the part is new.
        for record in self.parts():
            if not mismatches(record.descriptors, d):
                return record.fingerprint_id
        return None

    # --- branches ----------------------------------------------------------

    def branch(self, name: str, at: str | None = None) -> str:
        """Create branch `name` at `at` (default: the current tip) and return its commit id.

        Does not switch to it.
        """
        _check_branch_name(name)
        if (self.root / HEADS / name).exists():
            raise FileExistsError(f"branch already exists: {name}")
        commit_id = self.head() if at is None else self.resolve(at)
        if commit_id is None:
            raise ValueError(f"branch {self.current_branch()} has no commits yet")
        self._set_ref(f"{HEADS}/{name}", commit_id)
        return commit_id

    def branches(self) -> list[str]:
        """Names of the branches that have a ref, sorted.

        A new repository's main has no ref until its first commit.
        """
        return sorted(p.name for p in (self.root / HEADS).iterdir() if not p.name.startswith("."))

    def switch(self, name: str) -> None:
        """Make `name` the current branch. There is no working copy to update."""
        _check_branch_name(name)
        if not (self.root / HEADS / name).exists():
            raise KeyError(f"no branch named {name}")
        tmp = self.root / ".HEAD.tmp"
        tmp.write_text(f"ref: {HEADS}/{name}\n")
        os.replace(tmp, self.root / "HEAD")

    # --- read --------------------------------------------------------------

    def current_branch(self) -> str:
        """Name of the branch HEAD points at."""
        head = (self.root / "HEAD").read_text().strip()
        prefix = f"ref: {HEADS}/"
        if not head.startswith(prefix):
            raise ValueError(f"HEAD is not a branch ref: {head!r}")
        return head[len(prefix) :]

    def head(self) -> str | None:
        """Tip of the current branch, or None before its first commit."""
        ref = self.root / HEADS / self.current_branch()
        return ref.read_text().strip() if ref.exists() else None

    def read_commit(self, commit_id: str) -> Commit:
        data = self._read_json(commit_id)
        if data["type"] != "commit":
            raise ValueError(f"{commit_id} is a {data['type']}, not a commit")
        return model.commit_from_json(commit_id, data)

    def resolve(self, rev: str) -> str:
        """The full commit id for a branch name or a unique commit id prefix.

        A branch name wins over a commit prefix spelled the same way (a
        branch called "cafe"), as in Git.
        """
        if BRANCH_NAME.fullmatch(rev) and (self.root / HEADS / rev).exists():
            return (self.root / HEADS / rev).read_text().strip()
        prefix = rev.strip().lower()
        # Ids are hex; checking that also keeps glob characters out of the pattern.
        if not prefix or any(c not in "0123456789abcdef" for c in prefix):
            raise ValueError(f"not a branch or commit id: {rev!r}")
        found = [
            path.stem
            for path in self.objects.glob(f"{prefix}*.json")
            if json.loads(path.read_bytes())["type"] == "commit"
        ]
        if not found:
            raise KeyError(f"no commit starts with {prefix}")
        if len(found) > 1:
            raise ValueError(f"commit prefix {prefix} is ambiguous: {', '.join(sorted(found))}")
        return found[0]

    def log(self, branch: str | None = None) -> list[Commit]:
        """Commits from a tip back to the root, newest first, following first parents.

        The tip is `branch` (a branch name or commit id prefix), or the
        current branch's tip. First parents only: on a merge commit, the
        branch that was merged into.
        """
        out = []
        commit_id = self.head() if branch is None else self.resolve(branch)
        while commit_id:
            commit = self.read_commit(commit_id)
            out.append(commit)
            commit_id = commit.parents[0] if commit.parents else None
        return out

    def history(self) -> list[Commit]:
        """Every commit reachable from a branch, each listed before its parents.

        Among commits whose children are all listed, the newest comes
        first (timestamp, then id to break ties). Timestamps alone are not
        enough: clocks differ between machines, and a commit can carry an
        earlier time than its parent.
        """
        commits = {c: self.read_commit(c) for c in self._ancestors([self.resolve(b) for b in self.branches()])}
        # Children of each commit not listed yet; a commit is ready when none are left.
        waiting = {c: 0 for c in commits}
        for commit in commits.values():
            for parent in commit.parents:
                waiting[parent] += 1
        ready = [c for c, n in waiting.items() if n == 0]
        out = []
        while ready:
            newest = max(ready, key=lambda c: (commits[c].timestamp, c))
            ready.remove(newest)
            out.append(commits[newest])
            for parent in commits[newest].parents:
                waiting[parent] -= 1
                if waiting[parent] == 0:
                    ready.append(parent)
        return out

    def merge_base(self, a: str, b: str) -> str | None:
        """Nearest common ancestor of two commits (branch names or id prefixes).

        A commit counts as its own ancestor, so on a linear history the
        older commit is the base. None if the histories share nothing.
        Two branches that merged into each other ("criss-cross") can have
        several nearest common ancestors; that raises instead of picking
        one, since merge results would depend on the pick.
        """
        common = self._ancestors([self.resolve(a)]) & self._ancestors([self.resolve(b)])
        # A common ancestor is not nearest if it is an ancestor of another
        # common ancestor, i.e. reachable from one of their parents.
        parents = [p for c in common for p in self.read_commit(c).parents]
        nearest = common - self._ancestors(parents)
        if len(nearest) > 1:
            raise ValueError(f"several merge bases: {', '.join(sorted(nearest))}")
        return next(iter(nearest), None)

    def _ancestors(self, starts: list[str]) -> set[str]:
        """The given commits and every commit reachable from them through parents."""
        seen: set[str] = set()
        stack = list(starts)
        while stack:
            commit_id = stack.pop()
            if commit_id not in seen:
                seen.add(commit_id)
                stack.extend(self.read_commit(commit_id).parents)
        return seen

    def read_tree(self, tree: str) -> Tree:
        nodes: list[AssemblyNode] = []

        def load(address: str, parent: int | None) -> int:
            data = self._read_json(address)
            instance_id = len(nodes)
            nodes.append(None)  # reserve the depth-first slot
            children = tuple(load(child, instance_id) for child in data["children"])
            nodes[instance_id] = AssemblyNode(
                instance_id=instance_id,
                part_ref=data["part_ref"],
                name=data["name"],
                transform=tuple(tuple(row) for row in data["transform"]),
                parent=parent,
                children=children,
                material=data["material"],
                has_density=data["has_density"],
                frame=None if data["frame"] is None else tuple(tuple(row) for row in data["frame"]),
            )
            return instance_id

        roots = tuple(load(address, None) for address in self._read_json(tree)["roots"])
        return Tree(tree, tuple(nodes), roots)

    def read_part(self, fingerprint_id: str) -> PartRecord:
        return model.part_from_json(self._read_json(fingerprint_id))

    def parts(self) -> list[PartRecord]:
        records = []
        for path in sorted(self.objects.glob("*.json")):
            data = json.loads(path.read_bytes())
            if data["type"] == "part":
                records.append(model.part_from_json(data))
        return records

    def read_shape(self, source_ref: str) -> TopoDS_Shape:
        shape = TopoDS_Shape()
        BRepTools.Read_s(shape, io.BytesIO(self._path(source_ref, "brep").read_bytes()), BRep_Builder())
        return shape

    # --- objects -----------------------------------------------------------

    def _path(self, address: str, kind: str) -> Path:
        return self.objects / f"{address}.{kind}"

    def _read_json(self, address: str) -> dict:
        return json.loads(self._path(address, "json").read_bytes())

    def _write_json(self, address: str, data: dict) -> None:
        self._write_object(self._path(address, "json"), model.canonical_json(data))

    def _write_brep(self, shape: TopoDS_Shape) -> str:
        # Fixed format version and no triangulation, so the bytes depend only
        # on the geometry.
        buffer = io.BytesIO()
        BRepTools.Write_s(shape, buffer, False, False, TopTools_FormatVersion.TopTools_FormatVersion_VERSION_3)
        data = buffer.getvalue()
        address = model.sha256(data)
        self._write_object(self._path(address, "brep"), data)
        return address

    def _write_object(self, path: Path, data: bytes) -> None:
        if path.exists():
            return
        # Write to a temp file and rename, so a crash never leaves a partial
        # object under a valid address.
        fd, tmp = tempfile.mkstemp(dir=self.objects)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o444)
        os.replace(tmp, path)

    def _set_ref(self, ref: str, commit_id: str) -> None:
        path = self.root / ref
        # Write to a temp file and rename, as for objects. The leading dot
        # keeps the temp name out of the branch namespace.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".")
        with os.fdopen(fd, "w") as f:
            f.write(commit_id + "\n")
        os.replace(tmp, path)


def _check_branch_name(name: str) -> None:
    # A plain file name under refs/heads: no slashes, so no nested refs and
    # no path tricks, and no leading dot, which marks temp files there.
    if not BRANCH_NAME.fullmatch(name):
        raise ValueError(f"not a valid branch name: {name!r}")


def _git_author(cwd: Path) -> str:
    def get(key: str) -> str:
        result = subprocess.run(["git", "config", key], cwd=cwd, capture_output=True, text=True)
        return result.stdout.strip()

    name, email = get("user.name"), get("user.email")
    if not name or not email:
        raise ValueError("set git config user.name and user.email, or pass author= to Repo")
    return f"{name} <{email}>"
