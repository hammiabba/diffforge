"""The one-command demo in examples/demo builds a repo and prints the snapshot changelog."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent.parent
SNAPSHOT = ROOT / "tests" / "snapshots" / "demo_changelog.txt"


def _load_demo():
    spec = importlib.util.spec_from_file_location("run_demo", ROOT / "examples" / "demo" / "run_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_prints_the_commands_and_the_snapshot_changelog(tmp_path, monkeypatch, capsys):
    demo = _load_demo()
    # run() changes directory and sets the demo author; undo both afterwards.
    monkeypatch.chdir(tmp_path)
    for key, value in demo.AUTHOR.items():
        monkeypatch.setenv(key, value)

    demo.run(tmp_path)
    out = capsys.readouterr().out

    commands = [line for line in out.splitlines() if line.startswith("$ diffforge")]
    assert [c.split()[2] for c in commands] == ["init", "commit", "commit", "diff"]
    assert out.endswith(SNAPSHOT.read_text() + "\n")
    assert (tmp_path / ".diffforge" / "HEAD").is_file()
