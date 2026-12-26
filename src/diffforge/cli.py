"""Command line: diffforge init | commit <step> -m <msg> | branch [name] | switch <name> | log [rev] | diff <a> <b> | merge <branch> | serve.

These work on the repository in the current directory. Wherever a commit
is named, a branch name or a unique commit id prefix is accepted.
merge exits with 1 when conflicts are left, after printing them;
--take ours|theirs and --take-part <name>=ours|theirs resolve them.
serve [--port 8000] starts the read-only viewer API on this machine only, and
the viewer itself at / once it is built (web/dist).

diffforge calibrate <dir> [--csv path] needs no repository: it measures
descriptor noise in a folder of <part>-<source>.step files (D5).

diffforge eval [cases_dir] [--synthetic N] [--seed S] [--sweep] [--csv path]
[--fail-under-precision P] [--fail-under-recall R] [--max-false-change-rate F]
needs no repository either: it scores diff() on case folders (a.step,
b.step, expected.json), generating synthetic ones first if asked. It
measures only, so failing cases do not change the exit code; the --fail-*
and --max-* limits are an opt-in regression gate that exits with 1 when
the run falls short of them.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import uvicorn

from diffforge import calibrate, evaluate
from diffforge.diff import diff
from diffforge.interference import INTERFERENCE_MIN_VOLUME_MM3, Interference
from diffforge.match import leaves
from diffforge.merge import Take, merge
from diffforge.report import render, render_conflicts
from diffforge.server import create_app
from diffforge.store import Repo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="diffforge", description="Version control for STEP assemblies.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", help="create a repository in the current directory")

    commit = commands.add_parser("commit", help="record a STEP assembly as a new commit")
    commit.add_argument("step", help="path to a STEP file")
    commit.add_argument("-m", "--message", required=True, help="commit message")

    branch = commands.add_parser("branch", help="list branches, or create one at the current commit")
    branch.add_argument("name", nargs="?", help="name of the branch to create")

    switch = commands.add_parser("switch", help="make another branch the current one")
    switch.add_argument("name", help="branch name")

    log = commands.add_parser("log", help="list commits, newest first")
    log.add_argument("rev", nargs="?", help="branch or commit to start from (default: the current branch)")

    changes = commands.add_parser("diff", help="changelog between two commits")
    changes.add_argument("a", help="earlier commit: branch name, commit id or unique prefix")
    changes.add_argument("b", help="later commit: branch name, commit id or unique prefix")

    merging = commands.add_parser("merge", help="merge a branch into the current one")
    merging.add_argument("branch", help="branch name, commit id or unique prefix to merge")
    merging.add_argument("--take", choices=["ours", "theirs"], help="resolve every conflict by taking this side")
    merging.add_argument(
        "--take-part",
        action="append",
        default=[],
        metavar="NAME=SIDE",
        help="resolve the conflicts on one part by taking ours or theirs (repeatable; overrides --take)",
    )

    serve = commands.add_parser("serve", help="start the viewer and its read-only API on this repository")
    serve.add_argument("--port", type=int, default=8000, help="port on 127.0.0.1 (default: %(default)s)")

    measure = commands.add_parser("calibrate", help="measure descriptor noise across exports of the same parts")
    measure.add_argument("dir", help="folder of STEP files named <part>-<source>.step")
    measure.add_argument("--csv", default="calibration.csv", help="where to write every measurement (default: %(default)s)")

    scoring = commands.add_parser("eval", help="score diff() against case folders with known changes")
    scoring.add_argument(
        "cases_dir", nargs="?", default=DEFAULT_CASES, help="folder of case folders, also where synthetic ones go "
        "(default: %(default)s)"
    )
    scoring.add_argument("--synthetic", type=int, metavar="N", help="generate N synthetic cases first and score those")
    scoring.add_argument("--seed", type=int, default=0, help="seed for synthetic cases (default: %(default)s)")
    scoring.add_argument("--sweep", action="store_true", help="also run the move-distance sweep")
    scoring.add_argument("--csv", default="eval.csv", help="where to write one row per case (default: %(default)s)")
    scoring.add_argument("--fail-under-precision", type=float, metavar="P", help="exit with 1 if overall precision is below P")
    scoring.add_argument("--fail-under-recall", type=float, metavar="R", help="exit with 1 if overall recall is below R")
    scoring.add_argument(
        "--max-false-change-rate", type=float, metavar="F", help="exit with 1 if the false-change rate is above F"
    )

    args = parser.parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (FileNotFoundError, FileExistsError, KeyError, ValueError) as error:
        # KeyError's str() adds quotes, so print its message argument.
        message = error.args[0] if error.args else repr(error)
        print(f"diffforge: {message}", file=sys.stderr)
        return 1


def _init(args: argparse.Namespace) -> int:
    repo = Repo.init(Path.cwd())
    print(f"Initialized empty diffforge repository in {repo.root}")
    return 0


def _commit(args: argparse.Namespace) -> int:
    commit = Repo(Path.cwd()).commit(args.step, args.message)
    print(f"[{commit.id[:12]}] {commit.message}")
    return 0


def _branch(args: argparse.Namespace) -> int:
    repo = Repo(Path.cwd())
    if args.name is None:
        current = repo.current_branch()
        for name in repo.branches():
            print(f"{'*' if name == current else ' '} {name}")
        return 0
    commit_id = repo.branch(args.name)
    print(f"Created branch {args.name} at {commit_id[:12]}")
    return 0


def _switch(args: argparse.Namespace) -> int:
    Repo(Path.cwd()).switch(args.name)
    print(f"Switched to branch {args.name}")
    return 0


def _log(args: argparse.Namespace) -> int:
    for commit in Repo(Path.cwd()).log(args.rev):
        print(f"commit {commit.id}")
        print(f"Author: {commit.author}")
        print(f"Date:   {commit.timestamp}")
        print()
        print(f"    {commit.message}")
        print()
    return 0


def _diff(args: argparse.Namespace) -> int:
    repo = Repo(Path.cwd())
    a, b = repo.resolve(args.a), repo.resolve(args.b)
    print(render(diff(repo, a, b), leaves(repo, a), leaves(repo, b)), end="")
    return 0


def _interference_line(interference: Interference) -> str:
    a, b = interference.parts
    line = f"warning: {a} and {b} interfere: they share {interference.volume_mm3:.1f} mm³ in the merge"
    if interference.branch_volume_mm3 > INTERFERENCE_MIN_VOLUME_MM3:
        return line + f", more than the {interference.branch_volume_mm3:.1f} mm³ they share on either branch"
    return line + " but overlapped on neither branch"


def _merge(args: argparse.Namespace) -> int:
    repo = Repo(Path.cwd())
    ours = repo.head()
    result = merge(repo, args.branch, Take(args.take, _take_parts(args.take_part)))
    if result.status == "up_to_date":
        print("Already up to date.")
    elif result.status == "fast_forward":
        print(f"Fast-forward {repo.current_branch()} to {result.commit[:12]}")
    elif result.status == "merged":
        print(f"[{result.commit[:12]}] {repo.read_commit(result.commit).message}")
        for interference in result.interferences:
            print(_interference_line(interference))
    else:
        base, theirs = result.base, repo.resolve(args.branch)
        names = {n.instance_id: n.name for n in repo.read_tree(repo.read_commit(base).tree).nodes}
        conflicts = list(result.conflicts)
        print(render_conflicts(conflicts, leaves(repo, base), leaves(repo, ours), leaves(repo, theirs), names), end="")
        return 1
    return 0


def _take_parts(values: list[str]) -> dict[str, str]:
    """--take-part values, NAME=SIDE each, as {name: side}."""
    parts = {}
    for value in values:
        # Split at the last "=", so a part name may contain one.
        name, equals, side = value.rpartition("=")
        if not equals or not name:
            raise ValueError(f"--take-part expects NAME=ours or NAME=theirs, not {value!r}")
        parts[name] = side
    return parts


def _serve(args: argparse.Namespace) -> int:
    # Bound to localhost: the API has no authentication, so it is not
    # offered to the network.
    uvicorn.run(create_app(Path.cwd()), host="127.0.0.1", port=args.port)
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    measurements = calibrate.measure(calibrate.load_samples(args.dir))
    calibrate.write_csv(measurements, args.csv)
    print(calibrate.render_report(measurements, calibrate.summarize(measurements)), end="")
    print(f"\n{len(measurements)} measurements written to {args.csv}")
    return 0


DEFAULT_CASES = "eval_cases"
# The synthetic generator lives with the test fixtures it builds on, so it
# is only there in a source checkout, not in an installed package.
TESTS_DIR = Path(__file__).resolve().parents[2] / "tests"


def _eval(args: argparse.Namespace) -> int:
    limits = {
        "min_precision": args.fail_under_precision,
        "min_recall": args.fail_under_recall,
        "max_false_change_rate": args.max_false_change_rate,
    }
    gated = any(v is not None for v in limits.values())
    if gated and args.synthetic is None and args.sweep:
        raise ValueError("the gate scores cases; --sweep alone has none")
    if args.synthetic is None and not args.sweep:
        cases = evaluate.load_cases(args.cases_dir)
    elif args.synthetic is not None:
        folders = _generator().generate(args.cases_dir, args.synthetic, args.seed)
        cases = [evaluate.load_case(f) for f in folders]
    else:
        cases = []
    scores = evaluate.run_cases(cases, _progress)
    shortfalls = []
    if cases:
        summary = evaluate.summarize(scores)
        evaluate.write_csv(scores, args.csv)
        print(evaluate.render_summary(summary))
        print(evaluate.render_failures(scores), end="")
        print(f"\n{len(scores)} cases written to {args.csv}")
        shortfalls = evaluate.gate(summary, **limits)
    if args.sweep:
        folders = _generator().generate_sweep(args.cases_dir, args.seed)
        sweep = evaluate.run_cases([evaluate.load_case(f) for f in folders], _progress)
        print(("\n" if cases else "") + evaluate.render_sweep(evaluate.sweep_rows(sweep)), end="")
    for reason in shortfalls:
        print(f"diffforge: eval gate: {reason}", file=sys.stderr)
    return 1 if shortfalls else 0


def _generator():
    if not (TESTS_DIR / "eval" / "make_cases.py").is_file():
        raise FileNotFoundError("synthetic cases need a source checkout with tests/eval/make_cases.py")
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))
    return importlib.import_module("eval.make_cases")


def _progress(done: int, total: int, score: evaluate.CaseScore) -> None:
    # On stderr, so the markdown on stdout can be redirected to a file.
    print(f"\r{done}/{total} {score.case_id:<40}", end="\n" if done == total else "", file=sys.stderr, flush=True)


COMMANDS = {
    "init": _init,
    "commit": _commit,
    "branch": _branch,
    "switch": _switch,
    "log": _log,
    "diff": _diff,
    "merge": _merge,
    "serve": _serve,
    "calibrate": _calibrate,
    "eval": _eval,
}


if __name__ == "__main__":
    sys.exit(main())
