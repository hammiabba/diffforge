"""Command line: diffforge init | commit <step> -m <msg> | log | diff <a> <b>.

Works on the repository in the current directory. Commit ids may be given
as unique prefixes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from diffforge.diff import diff
from diffforge.match import leaves
from diffforge.report import render
from diffforge.store import Repo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="diffforge", description="Version control for STEP assemblies.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", help="create a repository in the current directory")

    commit = commands.add_parser("commit", help="record a STEP assembly as a new commit")
    commit.add_argument("step", help="path to a STEP file")
    commit.add_argument("-m", "--message", required=True, help="commit message")

    commands.add_parser("log", help="list commits, newest first")

    changes = commands.add_parser("diff", help="changelog between two commits")
    changes.add_argument("a", help="earlier commit id or unique prefix")
    changes.add_argument("b", help="later commit id or unique prefix")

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


def _log(args: argparse.Namespace) -> int:
    for commit in Repo(Path.cwd()).log():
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


COMMANDS = {"init": _init, "commit": _commit, "log": _log, "diff": _diff}


if __name__ == "__main__":
    sys.exit(main())
