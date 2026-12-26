"""Command line (spec step 6): init, commit, log, diff; later branch, merge, serve."""

import json
import os
import subprocess
import sys
from pathlib import Path

import eval.make_cases as make_cases
import pytest
from fixtures.make_diff_cases import FILES as DIFF
from fixtures.make_merge_cases import FILES as MERGE

import diffforge.cli
from diffforge.cli import main
from diffforge.interference import Interference

SNAPSHOT = Path(__file__).parent / "snapshots" / "demo_changelog.txt"
SRC = Path(__file__).parent.parent / "src"

# The author comes from git config; set it here so the tests do not depend
# on the machine's config (CI runners have none).
GIT_IDENTITY = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "user.name",
    "GIT_CONFIG_VALUE_0": "Test",
    "GIT_CONFIG_KEY_1": "user.email",
    "GIT_CONFIG_VALUE_1": "test@example.com",
}


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key, value in GIT_IDENTITY.items():
        monkeypatch.setenv(key, value)
    return tmp_path


def _run(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def _commit_id(capsys, step, message):
    code, out, _ = _run(capsys, "commit", str(step), "-m", message)
    assert code == 0
    short = out.split("]")[0].lstrip("[")
    _, log, _ = _run(capsys, "log")
    (full,) = [line.split()[1] for line in log.splitlines() if line.startswith(f"commit {short}")]
    return full


def test_init_creates_a_repository(workdir, capsys):
    code, out, _ = _run(capsys, "init")
    assert code == 0
    assert (workdir / ".diffforge" / "HEAD").is_file()
    assert "Initialized empty diffforge repository" in out


def test_init_twice_fails(workdir, capsys):
    _run(capsys, "init")
    code, _, err = _run(capsys, "init")
    assert code == 1
    assert "already exists" in err


def test_commit_and_log(workdir, capsys):
    _run(capsys, "init")
    code, out, _ = _run(capsys, "commit", str(DIFF["demo_a"]), "-m", "first version")
    assert code == 0
    assert out.startswith("[") and out.rstrip().endswith("] first version")
    _run(capsys, "commit", str(DIFF["demo_b"]), "-m", "second version")

    code, out, _ = _run(capsys, "log")
    assert code == 0
    messages = [line.strip() for line in out.splitlines() if line.startswith("    ")]
    assert messages == ["second version", "first version"]  # newest first
    assert out.count("Author: Test <test@example.com>") == 2


def test_diff_by_unique_prefix_prints_the_changelog(workdir, capsys):
    _run(capsys, "init")
    a = _commit_id(capsys, DIFF["demo_a"], "a")
    b = _commit_id(capsys, DIFF["demo_b"], "b")
    # The shortest prefixes that still tell the two commits apart.
    n = next(i for i in range(1, 64) if a[:i] != b[:i])
    code, out, _ = _run(capsys, "diff", a[:n], b[:n])
    assert code == 0
    assert out == SNAPSHOT.read_text()


def test_diff_with_unknown_commit_fails(workdir, capsys):
    _run(capsys, "init")
    a = _commit_id(capsys, DIFF["demo_a"], "a")
    other = "0" if a[0] != "0" else "1"
    code, out, err = _run(capsys, "diff", a, other)
    assert code == 1
    assert out == ""
    assert err == f"diffforge: no commit starts with {other}\n"


def test_commands_outside_a_repository_fail(workdir, capsys):
    code, _, err = _run(capsys, "log")
    assert code == 1
    assert "not a diffforge repository" in err


def test_commit_of_a_missing_file_fails(workdir, capsys):
    _run(capsys, "init")
    code, _, err = _run(capsys, "commit", "missing.step", "-m", "x")
    assert code == 1
    assert "missing.step" in err


def test_commit_requires_a_message(workdir, capsys):
    _run(capsys, "init")
    with pytest.raises(SystemExit):
        main(["commit", str(DIFF["demo_a"])])


def test_runs_as_a_program(workdir):
    # One end-to-end run through a real process: argv parsing and exit code.
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run([sys.executable, "-m", "diffforge.cli", "init"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([sys.executable, "-m", "diffforge.cli", "log"], env=env, capture_output=True, text=True)
    assert (result.returncode, result.stdout) == (0, "")


# --- branches -----------------------------------------------------------------


def _messages(log_output):
    return [line.strip() for line in log_output.splitlines() if line.startswith("    ")]


def test_branch_lists_branches_and_marks_the_current_one(workdir, capsys):
    _run(capsys, "init")
    _commit_id(capsys, DIFF["demo_a"], "a")
    code, out, _ = _run(capsys, "branch", "variant")
    assert code == 0
    assert out.startswith("Created branch variant at ")
    code, out, _ = _run(capsys, "branch")
    assert (code, out) == (0, "* main\n  variant\n")


def test_switch_commit_and_log_per_branch(workdir, capsys):
    _run(capsys, "init")
    _commit_id(capsys, DIFF["demo_a"], "base")
    _run(capsys, "branch", "variant")
    code, out, _ = _run(capsys, "switch", "variant")
    assert (code, out) == (0, "Switched to branch variant\n")
    _commit_id(capsys, DIFF["demo_b"], "on variant")
    _, out, _ = _run(capsys, "branch")
    assert out == "  main\n* variant\n"

    assert _messages(_run(capsys, "log")[1]) == ["on variant", "base"]
    assert _messages(_run(capsys, "log", "main")[1]) == ["base"]
    assert _messages(_run(capsys, "log", "variant")[1]) == ["on variant", "base"]


def test_diff_accepts_branch_names(workdir, capsys):
    _run(capsys, "init")
    _commit_id(capsys, DIFF["demo_a"], "a")
    _run(capsys, "branch", "variant")
    _run(capsys, "switch", "variant")
    _commit_id(capsys, DIFF["demo_b"], "b")
    code, out, _ = _run(capsys, "diff", "main", "variant")
    assert code == 0
    assert out == SNAPSHOT.read_text()


def test_branch_errors_are_reported(workdir, capsys):
    _run(capsys, "init")
    code, _, err = _run(capsys, "branch", "variant")
    assert (code, err) == (1, "diffforge: branch main has no commits yet\n")
    _commit_id(capsys, DIFF["demo_a"], "a")
    _run(capsys, "branch", "variant")
    code, _, err = _run(capsys, "branch", "variant")
    assert (code, err) == (1, "diffforge: branch already exists: variant\n")
    code, _, err = _run(capsys, "switch", "nope")
    assert (code, err) == (1, "diffforge: no branch named nope\n")
    code, _, err = _run(capsys, "log", "nope")
    assert (code, err) == (1, "diffforge: not a branch or commit id: 'nope'\n")


# --- merge ----------------------------------------------------------------------


def _fork(capsys, ours: str, theirs: str) -> None:
    """main: base - ours, variant: base - theirs (merge fixture variants); main is current."""
    _run(capsys, "init")
    _run(capsys, "commit", str(MERGE["base"]), "-m", "base")
    _run(capsys, "branch", "variant")
    _run(capsys, "commit", str(MERGE[ours]), "-m", ours)
    _run(capsys, "switch", "variant")
    _run(capsys, "commit", str(MERGE[theirs]), "-m", theirs)
    _run(capsys, "switch", "main")


def test_merge_commits_a_clean_merge(workdir, capsys):
    _fork(capsys, "bracket_moved", "bracket_reshaped")
    code, out, _ = _run(capsys, "merge", "variant")
    assert code == 0
    assert out.startswith("[") and out.rstrip().endswith("] Merge variant into main")
    assert _messages(_run(capsys, "log")[1]) == ["Merge variant into main", "bracket_moved", "base"]
    code, out, _ = _run(capsys, "diff", "variant", "main")
    assert "bracket: moved 5.0 mm +X" in out


def test_merge_with_conflicts_prints_them_and_fails(workdir, capsys):
    _fork(capsys, "bracket_moved", "bracket_moved_other")
    code, out, _ = _run(capsys, "merge", "variant")
    assert code == 1
    assert out == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  bracket: moved differently on the two branches\n"
        "    ours:   moved 5.0 mm +X\n"
        "    theirs: moved 6.0 mm +Y\n"
    )
    assert _messages(_run(capsys, "log")[1]) == ["bracket_moved", "base"]


@pytest.mark.parametrize("flags, winner", [(["--take", "theirs"], "theirs"), (["--take-part", "bracket=ours"], "ours")])
def test_merge_resolves_conflicts_by_taking_a_side(workdir, capsys, flags, winner):
    _fork(capsys, "bracket_moved", "bracket_moved_other")
    code, out, _ = _run(capsys, "merge", "variant", *flags)
    assert code == 0
    assert out.startswith("[")
    assert out.endswith(
        "] Merge variant into main\n"
        "\n"
        "Resolved conflicts:\n"
        f"  bracket: moved differently on the two branches; took {winner}\n"
    )
    # Theirs' move won only if the merge puts the bracket where the branch has it.
    _, out, _ = _run(capsys, "diff", "variant", "main")
    assert out.endswith("No changes.\n") == (winner == "theirs")


def test_merge_warns_about_parts_it_puts_into_each_other(workdir, capsys):
    _fork(capsys, "bracket_moved_onto_bolt", "bolt_added")
    code, out, _ = _run(capsys, "merge", "variant")
    assert code == 0
    assert out.endswith(
        "] Merge variant into main\n"
        "warning: bolt_3 and bracket interfere: they share 269.4 mm³ in the merge but overlapped on neither branch\n"
    )


def test_a_warning_names_the_volume_a_branch_already_shared():
    # The same pair already sharing volume on a branch is reported only for what the merge adds.
    line = diffforge.cli._interference_line(Interference(("bolt_1", "plate"), 300.0, 226.2))
    assert line == (
        "warning: bolt_1 and plate interfere: they share 300.0 mm³ in the merge,"
        " more than the 226.2 mm³ they share on either branch"
    )


def test_merge_refuses_a_bad_take_part(workdir, capsys):
    _fork(capsys, "bracket_moved", "bracket_moved_other")
    code, _, err = _run(capsys, "merge", "variant", "--take-part", "bracket")
    assert (code, err) == (1, "diffforge: --take-part expects NAME=ours or NAME=theirs, not 'bracket'\n")
    code, _, err = _run(capsys, "merge", "variant", "--take-part", "pin=ours")
    assert (code, err) == (1, "diffforge: no conflict to resolve on pin\n")
    assert _messages(_run(capsys, "log")[1]) == ["bracket_moved", "base"]


def test_merge_up_to_date_and_fast_forward(workdir, capsys):
    _fork(capsys, "bracket_moved", "bracket_reshaped")
    _run(capsys, "merge", "variant")
    code, out, _ = _run(capsys, "merge", "variant")
    assert (code, out) == (0, "Already up to date.\n")

    _run(capsys, "switch", "variant")
    code, out, _ = _run(capsys, "merge", "main")
    assert code == 0
    assert out.startswith("Fast-forward variant to ")
    assert _messages(_run(capsys, "log")[1])[0] == "Merge variant into main"


def test_merge_errors_are_reported(workdir, capsys):
    _run(capsys, "init")
    code, _, err = _run(capsys, "merge", "main")
    assert (code, err) == (1, "diffforge: branch main has no commits yet\n")
    _run(capsys, "commit", str(MERGE["base"]), "-m", "base")
    code, _, err = _run(capsys, "merge", "nope")
    assert (code, err) == (1, "diffforge: not a branch or commit id: 'nope'\n")


def test_calibrate_prints_the_report_and_writes_the_csv(workdir, capsys):
    built_in = Path(__file__).parent / "fixtures" / "calibration"
    code, out, err = _run(capsys, "calibrate", str(built_in), "--csv", "noise.csv")
    assert code == 0, err
    assert out.startswith("Calibration: 30 files, 5 parts")
    assert "Flags: none" in out
    header = (workdir / "noise.csv").read_text().splitlines()[0]
    assert header == "kind,field,part_a,source_a,part_b,source_b,abs_diff,rel_diff,note"


def test_calibrate_reports_a_bad_folder(workdir, capsys):
    code, _, err = _run(capsys, "calibrate", str(workdir))
    assert code == 1
    assert "no STEP files" in err


def _fake_uvicorn(monkeypatch) -> list[dict]:
    """Replace uvicorn.run with a recorder, so the test starts no server."""
    calls = []
    monkeypatch.setattr(diffforge.cli.uvicorn, "run", lambda app, **kwargs: calls.append({"app": app, **kwargs}))
    return calls


@pytest.mark.parametrize("flags, port", [([], 8000), (["--port", "8123"], 8123)])
def test_serve_starts_the_api_on_localhost(workdir, capsys, monkeypatch, flags, port):
    _run(capsys, "init")
    calls = _fake_uvicorn(monkeypatch)
    code, _, _ = _run(capsys, "serve", *flags)
    assert code == 0
    (call,) = calls
    assert (call["host"], call["port"]) == ("127.0.0.1", port)
    assert any(getattr(route, "path", None) == "/api/branches" for route in call["app"].routes)


def test_serve_needs_a_repository(workdir, capsys, monkeypatch):
    calls = _fake_uvicorn(monkeypatch)
    code, _, err = _run(capsys, "serve")
    assert (code, calls) == (1, [])
    assert err.startswith("diffforge: not a diffforge repository")


# --- eval -------------------------------------------------------------------


def test_eval_generates_synthetic_cases_and_prints_the_summary(workdir, capsys):
    code, out, err = _run(capsys, "eval", "cases", "--synthetic", "3", "--seed", "0", "--csv", "scores.csv")
    assert code == 0
    assert "## Evaluation: 3 cases" in out
    assert "| **all** |" in out and "matching accuracy" in out
    assert "3 cases written to scores.csv" in out
    assert len((workdir / "scores.csv").read_text().splitlines()) == 4  # header + 3 rows
    assert sorted(p.name for p in (workdir / "cases").iterdir()) == ["s0-000-move", "s0-001-small_move", "s0-002-rotate"]
    assert "3/3" in err  # progress goes to stderr


def test_eval_scores_an_existing_cases_folder_and_lists_failures(workdir, capsys):
    case = workdir / "cases" / "inch"
    case.mkdir(parents=True)
    (case / "a.step").write_bytes(DIFF["base"].read_bytes())
    (case / "b.step").write_bytes(DIFF["rotated"].read_bytes())
    # The bracket did turn, so expecting nothing is a failing case.
    (case / "expected.json").write_text('{"category": "hand", "changes": []}')
    code, out, _ = _run(capsys, "eval", "cases")
    assert code == 0  # failures are measurements, not errors
    assert "## Failing cases (1)" in out
    assert "- inch (hand)" in out and "not expected: moved(bracket)" in out
    assert (workdir / "eval.csv").is_file()


def _rotated_bracket_case(workdir, changes):
    case = workdir / "cases" / "turn"
    case.mkdir(parents=True)
    (case / "a.step").write_bytes(DIFF["base"].read_bytes())
    (case / "b.step").write_bytes(DIFF["rotated"].read_bytes())
    (case / "expected.json").write_text(json.dumps({"category": "hand", "changes": changes}))


def test_eval_gate_passes_when_the_run_meets_its_limits(workdir, capsys):
    _rotated_bracket_case(workdir, [{"kind": "moved", "before": "bracket", "after": "bracket"}])
    gate = ("--fail-under-precision", "1", "--fail-under-recall", "1")
    code, _, err = _run(capsys, "eval", "cases", *gate)
    assert code == 0
    assert "eval gate" not in err


def test_eval_gate_exits_with_one_and_says_which_limit_failed(workdir, capsys):
    # The bracket turned but nothing was expected: precision 0, and the
    # one zero-change case reported a record.
    _rotated_bracket_case(workdir, [])
    code, out, err = _run(capsys, "eval", "cases", "--fail-under-precision", "0.9", "--max-false-change-rate", "0")
    assert code == 1
    assert "## Evaluation: 1 cases" in out  # the report is still printed
    assert "diffforge: eval gate: false-change rate 1.000 is above 0" in err
    assert "diffforge: eval gate: precision 0.000 is below 0.9" in err


def test_eval_gate_needs_cases_to_score(workdir, capsys):
    code, _, err = _run(capsys, "eval", "cases", "--sweep", "--fail-under-recall", "1")
    assert code == 1
    assert "the gate scores cases" in err


def test_eval_sweep_prints_the_sweep_table(workdir, capsys, monkeypatch):
    small = make_cases.sweep_plans
    monkeypatch.setattr(make_cases, "sweep_plans", lambda seed: small(seed, distances=(1e-5, 0.5), trials=1))
    code, out, _ = _run(capsys, "eval", "cases", "--sweep")
    assert code == 0
    assert "## Move sweep" in out
    assert "| 1e-05 | 1 | 0 |" in out and "| 0.5 | 1 | 1 |" in out
    assert "## Evaluation" not in out  # no synthetic run asked for


def test_eval_reports_a_folder_without_cases(workdir, capsys):
    code, _, err = _run(capsys, "eval", str(workdir))
    assert code == 1
    assert "no case folders" in err
