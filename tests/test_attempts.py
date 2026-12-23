import json
import subprocess
from types import SimpleNamespace

import pytest

from reviewbot import tasks
from reviewbot.attempts import (
    Attempt,
    change_signature,
    find_repeat,
    format_attempts,
    format_failure_change,
    format_repeat_feedback,
    raised_exceptions,
)
from reviewbot.clone_cache import Checkout, CloneCache, FileChange
from reviewbot.prompts import CONTEXT_TAIL_RESERVE_CHARS
from tests.test_verify_retry import _call, _cfg, _FakeCloneCache, _res


def _change(content: str, path="a.py", status="M"):
    return FileChange(status, path, content.encode(), "100644")


def _attempt(number=1, patch="+x = 1", signature="sig1", **kw):
    kw.setdefault("tests", {"t.py::a": True, "t.py::b": False})
    return Attempt(
        number=number, patch=patch, signature=signature, verdict="not_fixed", **kw
    )


def test_signature_ignores_python_formatting_and_comments():
    one = change_signature([_change("f(A(x), B(y))\n")])
    assert one == change_signature([_change("# why\nf(\n    A(x),\n    B(y),\n)\n")])
    assert one != change_signature([_change("f(A(x), B(z))\n")])


def test_signature_keeps_everything_else_exact():
    assert change_signature([]) == ""
    assert change_signature([_change("a  b", "x.md")]) != change_signature(
        [_change("a b", "x.md")]
    )
    # Unparseable Python falls back to its bytes.
    assert change_signature([_change("def (")]) != change_signature([_change("def  (")])
    assert change_signature([_change("x", "a.md")]) != change_signature(
        [_change("x", "b.md")]
    )
    both = [_change("x", "a.md"), _change("y", "b.md")]
    assert change_signature(both) == change_signature(both[::-1])


def test_an_unknown_signature_never_matches():
    assert find_repeat("", [_attempt(signature="")]) is None
    assert find_repeat("sig1", [_attempt()]).number == 1


def test_attempt_reads_the_verdict_artifact():
    a = Attempt.from_verdict(
        number=2,
        patch="p",
        signature="s",
        verdict="broke_others",
        detail={
            "targeted": [
                {"nodeid": "t.py::a", "baseline": "failed", "patched": "green"},
                {"nodeid": "t.py::b", "baseline": "failed", "patched": "failed"},
            ],
            "collateral_new_failures": ["t.py::c"],
        },
    )
    assert a.tests == {"t.py::a": True, "t.py::b": False}
    assert a.broke == ("t.py::c",)
    text = format_repeat_feedback(a)
    assert "attempt 2" in text and "`t.py::c`: newly broken" in text


def test_history_shows_each_diff_with_its_outcomes_within_budget():
    text = format_attempts([_attempt(1, "+one"), _attempt(2, "+two" * 5000)], 2000)
    assert "`t.py::a`: passed" in text and "`t.py::b`: still failed" in text
    assert "+one" in text and "more characters not shown" in text
    assert len(text) < 3200
    assert format_attempts([], 2000) == ""


def test_retry_block_stays_within_the_reserve():
    tbs = {f"t.py::t{i}": "x" * 20000 for i in range(5)}
    attempts = [_attempt(1, "+" * 9000), _attempt(2, "+" * 9000)]
    text = tasks._format_retry_feedback(
        _res("not_fixed", tracebacks=tbs), attempts, max_chars=32000
    )
    assert len(text) <= CONTEXT_TAIL_RESERVE_CHARS
    assert text.index("### Attempt 1") < text.index("### Attempt 2")
    assert text.index("### Attempt 2") < text.index("### t.py::t0")


# ── The rounds loop ─────────────────────────────────────────────────────────


def _rounds(monkeypatch, plans, results):
    seen = []

    def prepare(cfg, req, **kw):
        seen.append((req.context, list(kw["rejected_attempts"])))
        return plans.pop(0)

    monkeypatch.setattr(tasks, "prepare_task", prepare)
    monkeypatch.setattr(tasks, "publish_task", lambda *a, **k: results.pop(0))
    return seen


def _plan(patch, **kw):
    return tasks.TaskPlan(title="t", body="b", patch=patch, **kw)


def test_round_three_sees_both_earlier_attempts(monkeypatch):
    def rejected(green):
        r = _res("not_fixed", no_change=True, tracebacks={"t.py::x": "boom"})
        r.verify_detail = {
            "targeted": [
                {"nodeid": n, "patched": "green" if n == green else "failed"}
                for n in ("t.py::a", "t.py::b")
            ]
        }
        return r

    seen = _rounds(
        monkeypatch,
        [_plan("+first", signature="1"), _plan("+second", signature="2"), _plan("+3")],
        [rejected("t.py::a"), rejected("t.py::b"), _res("fixed")],
    )
    result, _ = _call(_cfg(on_gpu=True, rounds=2))
    assert result.verify_verdict == "fixed"
    assert seen[0][1] == []
    assert "+first" in seen[1][0] and "+second" not in seen[1][0]
    context, attempts = seen[2]
    assert "+first" in context and "+second" in context
    assert [a.signature for a in attempts] == ["1", "2"]
    assert attempts[1].tests == {"t.py::a": False, "t.py::b": True}


def test_a_patch_repeated_after_the_warning_ends_the_job(monkeypatch):
    first = _res("not_fixed", no_change=True)
    published = [first]
    _rounds(
        monkeypatch,
        [_plan("+p", signature="1"), _plan("+p", signature="1", repeats_attempt=1)],
        published,
    )
    result, cache = _call(_cfg(on_gpu=True, rounds=2), _FakeCloneCache())
    assert result is first and published == []  # no second GPU run
    assert cache.resets == 2


# ── The in-loop gate, on a real repository ──────────────────────────────────


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 0\ny = 0\n")
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"],
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    return Checkout(str(root), "base", str(root / ".git"), "o", "r"), CloneCache(
        str(tmp_path / "cache")
    )


def _validate(repo, new, monkeypatch, report, attempts):
    checkout, cache = repo
    monkeypatch.setattr(tasks, "_run_repo_normalizer", lambda *a: (0, ""))
    monkeypatch.setattr(tasks, "_expectation_shape_problems", lambda *a: [])
    monkeypatch.setattr(tasks, "_condense_added_comments", lambda *a, **k: None)
    edits = [{"path": "a.py", "old": "x = 0", "new": new}]
    return tasks._validate_patch(
        SimpleNamespace(task_normalize_command=["true"]),
        checkout=checkout,
        clone_cache=cache,
        content=json.dumps({"title": "t", "body": "b", "edits": edits}),
        emit=lambda *a: None,
        report=report,
        rejected_attempts=attempts,
    )


def test_gate_returns_a_repeat_once_then_marks_it(repo, monkeypatch):
    report = {}
    assert _validate(repo, "x = 1", monkeypatch, report, []) == (None, True)
    attempts = [_attempt(signature=report["signature"])]

    report = {}
    feedback, prepared = _validate(repo, "x = 1  # new", monkeypatch, report, attempts)
    assert "attempt 1" in feedback and not prepared
    assert report["rejection"] == "duplicate" and report["repeats_attempt"] == 1

    assert _validate(repo, "x = (1)", monkeypatch, report, attempts) == (None, True)
    assert report["repeats_attempt"] == 1


def test_gate_returns_a_patch_the_normalizer_undid(repo, monkeypatch):
    checkout, cache = repo
    logs = []

    def restore(cfg, checkout, emit):
        subprocess.run(["git", "-C", checkout.path, "checkout", "HEAD", "--", "."])
        return 0, ""

    monkeypatch.setattr(tasks, "_run_repo_normalizer", restore)
    monkeypatch.setattr(tasks, "_expectation_shape_problems", lambda *a: [])
    monkeypatch.setattr(tasks, "_condense_added_comments", lambda *a, **k: None)
    edits = [{"path": "a.py", "old": "x = 0", "new": "x = 1"}]
    report = {}
    feedback, prepared = tasks._validate_patch(
        SimpleNamespace(task_normalize_command=["true"]),
        checkout=checkout,
        clone_cache=cache,
        content=json.dumps({"title": "t", "body": "b", "edits": edits}),
        emit=lambda kind, text: logs.append(text),
        report=report,
        rejected_attempts=[],
    )
    assert not prepared and "# Copied from" in feedback and "modular_" in feedback
    assert report["rejection"] == "undone" and report["signature"] == ""
    assert not any("normalizer is clean" in t for t in logs)

    # The corrected patch survives and is accepted.
    assert _validate(repo, "x = 1", monkeypatch, report, []) == (None, True)
    assert report["rejection"] == ""


def test_gate_accepts_a_new_change_after_a_repeat(repo, monkeypatch):
    report = {}
    _validate(repo, "x = 1", monkeypatch, report, [])
    attempts = [_attempt(signature=report["signature"])]
    report = {}
    _validate(repo, "x = 1", monkeypatch, report, attempts)
    assert _validate(repo, "x = 2", monkeypatch, report, attempts) == (None, True)
    assert report["repeats_attempt"] == 0


# ── A failure that changed kind ─────────────────────────────────────────────

CRASH = "E   AttributeError: no attribute 'x'\nsrc/a.py:313: AttributeError"
MISMATCH = "E   AssertionError: not close\ntests/t.py:363: AssertionError"


def test_raised_exceptions_reads_the_line_that_closes_the_traceback():
    oom = "src/a.py:1: in f\n    g()\nsrc/b.py:15: torch.OutOfMemoryError"
    # The verify report appends the compared values after the closing line.
    compared = f"{MISMATCH}\n\nCompared values, in full:\nactual = [1.0]"
    assert raised_exceptions({"a": oom, "b": compared, "c": "", "d": "cut"}) == {
        "a": "OutOfMemoryError",
        "b": "AssertionError",
    }


def test_failure_change_only_when_a_crash_became_an_assertion():
    crash, mismatch = {"t": "AttributeError"}, {"t": "AssertionError"}
    text = format_failure_change(crash, mismatch)
    assert "`AttributeError`" in text and '("cuda", 8)' in text
    assert "Never record it" in text
    assert format_failure_change(mismatch, mismatch) == ""
    assert format_failure_change(crash, crash) == ""
    assert format_failure_change(crash, {"t": "TypeError"}) == ""
    # The out-of-memory guidance says to leave expected values alone.
    assert format_failure_change({"t": "OutOfMemoryError"}, mismatch) == ""
    # Nothing known about the original failure: say nothing.
    assert format_failure_change({}, mismatch) == ""
    assert format_failure_change(crash, {"other": "AssertionError"}) == ""


def test_retry_request_puts_the_change_in_the_instruction():
    req = tasks.TaskRequest(
        "o", "r", "main", "Fix it.", "ctx", reproduced_exceptions={"t": "TypeError"}
    )
    changed = tasks._retry_request(
        req, _res("not_fixed", tracebacks={"t": MISMATCH}), [_attempt()]
    )
    assert changed.instruction.startswith("Fix it.\n\n── The failure has changed")
    assert "Attempt 1" in changed.context
    same = tasks._retry_request(
        req, _res("not_fixed", tracebacks={"t": CRASH}), [_attempt()]
    )
    assert same.instruction == "Fix it."
    assert req.instruction == "Fix it."
