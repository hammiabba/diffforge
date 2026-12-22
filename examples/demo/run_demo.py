"""Build the demo repository from the committed fixtures and print its diff.

    .venv/bin/python examples/demo/run_demo.py [DIR]

Runs diffforge init, commits demo_a.step and demo_b.step, then diffs
them, echoing each command. DIR must not already hold a repository; by
default a new temporary directory is used. The changes between the two
files are the spec's ground-truth demo pair: a hole in the mount plate
goes from 6 to 8 mm, the bolt moves 5 mm, the washer is removed, a nut is
added, and the parts are renamed.
"""

import os
import sys
import tempfile
from pathlib import Path

from diffforge.cli import main
from diffforge.store import Repo

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
VERSIONS = [
    (FIXTURES / "demo_a.step", "Base assembly with 6 mm plate hole"),
    (FIXTURES / "demo_b.step", "Open hole to 8 mm, move bolt, swap washer for nut"),
]
# A fixed author, so the demo does not need or use the caller's git identity.
AUTHOR = {
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "user.name",
    "GIT_CONFIG_VALUE_0": "Demo",
    "GIT_CONFIG_KEY_1": "user.email",
    "GIT_CONFIG_VALUE_1": "demo@example.com",
}


def run(directory: Path) -> None:
    os.environ.update(AUTHOR)
    os.chdir(directory)
    _cli(["init"])
    for step, message in VERSIONS:
        _cli(["commit", str(step), "-m", message], shown=f'commit {step.name} -m "{message}"')
    newest, oldest = (c.id[:8] for c in Repo(directory).log())
    _cli(["diff", oldest, newest])


def _cli(argv: list[str], shown: str | None = None) -> None:
    """Run one diffforge command, echoing it first (`shown` keeps fixture paths short)."""
    print("$ diffforge " + (shown or " ".join(argv)), flush=True)
    if main(argv) != 0:
        sys.exit(1)
    print(flush=True)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="diffforge-demo-"))
    target.mkdir(parents=True, exist_ok=True)
    run(target.resolve())
    print(f"Demo repository: {target.resolve()}")
