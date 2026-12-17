import types

from reviewbot import budget, tasks, verify


def _cfg(on_gpu: bool, rounds: int = 2, reproduce_first: bool = False):
    return types.SimpleNamespace(
        verify_on_gpu=on_gpu,
        verify_max_rounds=rounds,
        verify_reproduce_first=reproduce_first,
        classify_max_tokens=4096,
        reproduce_block_chars=32000,
    )


def _req(context="original context"):
    return tasks.TaskRequest(
        owner="huggingface",
        repo="transformers",
        base_ref="main",
        instruction="fix it",
        context=context,
    )


class _FakeCloneCache:
    def __init__(self):
        self.resets = 0

    def reset_worktree(self, checkout):
        self.resets += 1


def _install(monkeypatch, results):
    """Make prepare_task a no-op and publish_task pop from `results`, recording
    the context each round saw. Returns the recorder."""
    seen_contexts = []

    def fake_prepare(cfg, req, **kwargs):
        seen_contexts.append(req.context)
        return tasks.TaskPlan(title="t", body="b", patch="p")

    def fake_publish(cfg, gh, req, plan, **kwargs):
        return results.pop(0)

    monkeypatch.setattr(tasks, "prepare_task", fake_prepare)
    monkeypatch.setattr(tasks, "publish_task", fake_publish)
    return seen_contexts


def _call(cfg, seen_cache=None):
    cc = seen_cache or _FakeCloneCache()
    result = tasks.prepare_and_publish_candidate(
        cfg,
        gh=object(),
        candidate_req=_req(),
        checkout=object(),
        clone_cache=cc,
        existing_diff=None,
        job_id="job1234",
        emit=lambda *_a: None,
    )
    return result, cc


def _res(verdict=None, no_change=False, tracebacks=None):
    return tasks.TaskResult(
        mode="new_pr",
        no_change=no_change,
        verify_verdict=verdict,
        verify_tracebacks=tracebacks or {},
    )


def test_should_retry():
    assert verify.should_retry("not_fixed")
    assert verify.should_retry("broke_others")
    assert not verify.should_retry("already_passing")
    assert not verify.should_retry("fixed")
    assert not verify.should_retry("timeout")
    assert not verify.should_retry("")


def test_no_retry_when_disabled(monkeypatch):
    # verify off => single attempt even if a verdict is present.
    seen = _install(monkeypatch, [_res(verdict="not_fixed", no_change=True)])
    result, cc = _call(_cfg(on_gpu=False))
    assert result.verify_verdict == "not_fixed"
    assert len(seen) == 1
    assert cc.resets == 0


def test_retries_then_fixes(monkeypatch):
    seen = _install(
        monkeypatch,
        [
            _res(verdict="not_fixed", no_change=True, tracebacks={"t1": "boom1"}),
            _res(verdict="not_fixed", no_change=True, tracebacks={"t2": "boom2"}),
            _res(verdict="fixed"),
        ],
    )
    result, cc = _call(_cfg(on_gpu=True, rounds=2))
    assert result.verify_verdict == "fixed"
    assert len(seen) == 3  # first + 2 retries
    assert cc.resets == 2  # reset before each retry, not the first
    # Round 2 saw round 1's traceback; round 3 saw round 2's traceback.
    assert "boom1" in seen[1]
    assert "boom2" in seen[2]
    # Feedback is appended to the ORIGINAL context (does not compound).
    assert seen[2].startswith("original context")


def test_retries_exhausted_returns_last(monkeypatch):
    _install(
        monkeypatch,
        [_res(verdict="not_fixed", no_change=True) for _ in range(3)],
    )
    result, _ = _call(_cfg(on_gpu=True, rounds=2))
    assert result.verify_verdict == "not_fixed"
    assert result.no_change


def test_non_retryable_verdict_stops_immediately(monkeypatch):
    seen = _install(
        monkeypatch,
        [_res(verdict="already_passing", no_change=True), _res(verdict="fixed")],
    )
    result, _ = _call(_cfg(on_gpu=True, rounds=2))
    assert result.verify_verdict == "already_passing"
    assert len(seen) == 1  # no retry


def test_fixed_first_try_no_retry(monkeypatch):
    seen = _install(monkeypatch, [_res(verdict="fixed")])
    result, cc = _call(_cfg(on_gpu=True, rounds=2))
    assert result.verify_verdict == "fixed"
    assert len(seen) == 1
    assert cc.resets == 0


def test_format_feedback_includes_verdict_and_tracebacks():
    res = _res(
        verdict="not_fixed", tracebacks={"tests/x.py::T::t": "AssertionError: nope"}
    )
    fb = tasks._format_verify_feedback(res)
    assert "not_fixed" in fb
    assert "tests/x.py::T::t" in fb
    assert "AssertionError: nope" in fb


def test_with_verify_feedback_appends_context():
    req = _req("base ctx")
    out = tasks._with_verify_feedback(req, "FEEDBACK")
    assert out.context == "base ctx\n\nFEEDBACK"
    assert req.context == "base ctx"  # original untouched


# ── The verdict must survive a PASSING gate, not only a failing one ──────────
# Every published job in prod stored `verify_verdict=None` while the ones that
# produced no PR carried it, so the field read as "the gate never ran" exactly
# where it had run and passed. Both `_commit_changes` success paths dropped it.


def _full_cfg():
    """The real Config: `_commit_changes` renders a PR body, which the
    SimpleNamespace `_cfg` above (built for the rounds loop) cannot satisfy."""
    from tests.test_tasks import _make_cfg

    return _make_cfg()


class _VerdictGH:
    """Minimal Git Data API fake for the two `_commit_changes` publish paths."""

    def __init__(self):
        self.created_pr = None
        self.deleted = []
        self.updated_refs = []

    def get_ref_sha(self, owner, repo, ref):
        return "parentsha"

    def get_commit_tree_sha(self, owner, repo, commit_sha):
        return "basetree"

    def create_blob(self, owner, repo, content):
        return "blob1"

    def create_tree(self, owner, repo, base_tree, entries):
        return "newtree"

    def create_commit(self, owner, repo, *, message, tree_sha, parents):
        return "newcommit"

    def create_ref(self, owner, repo, ref, sha):
        return {"ref": ref}

    def update_ref(self, owner, repo, ref, sha, *, force=False):
        self.updated_refs.append((ref, sha, force))
        return {}

    def delete_ref(self, owner, repo, ref):
        self.deleted.append(ref)

    def create_pull_request(self, owner, repo, *, title, head, base, body, draft=False):
        self.created_pr = {"head": head, "body": body}
        return {"number": 99, "html_url": "u", "node_id": "n"}

    def mark_pull_request_ready(self, node_id):
        pass

    def request_reviewers(self, owner, repo, number, reviewers):
        return list(reviewers)


def _commit(mode, verdict, monkeypatch, defer_pr=False):
    from reviewbot.clone_cache import FileChange

    monkeypatch.setattr(
        tasks, "post_task_pr_created_notification", lambda **_k: None, raising=False
    )
    gh = _VerdictGH()
    req = tasks.TaskRequest(
        owner="acme",
        repo="widget",
        base_ref="main",
        instruction="fix",
        context="",
        mode=mode,
        defer_pr=defer_pr,
        pr_number=7 if mode == "existing_pr" else None,
        head_branch="serge/fix-old" if mode == "existing_pr" else None,
    )
    result = tasks._commit_changes(
        _full_cfg(),
        gh,
        req,
        changes=[FileChange(path="a.txt", status="M", content=b"x", mode="100644")],
        plan=tasks.TaskPlan(title="t", body="b", patch="p"),
        job_id="job12345",
        emit_fn=lambda *_a: None,
        verify=lambda parent, candidate: verify.VerifyOutcome(verdict=verdict),
    )
    return result, gh


def test_changed_failure_reaches_recap_and_only_a_later_fixed_pr(monkeypatch):
    from reviewbot.clone_cache import FileChange

    change = "OutOfMemoryError → AssertionError"
    row = {
        "nodeid": "x.py::t",
        "baseline": "failed",
        "patched": "failed",
        "failure_changed": change,
    }
    red = verify.VerifyOutcome(verdict="not_fixed", result={"targeted": [row, row]})
    green = verify.VerifyOutcome(verdict="fixed", run_url="https://example.org/run")
    outcomes = iter([red, green])
    gh = _VerdictGH()
    results = []

    def publish(cfg, client, req, plan, **kwargs):
        result = tasks._commit_changes(
            _full_cfg(),
            gh,
            req,
            plan=plan,
            changes=[FileChange(path="a.txt", status="M", content=b"x", mode="100644")],
            job_id=kwargs["job_id"],
            emit_fn=kwargs["emit"],
            verify=lambda *_: next(outcomes),
        )
        results.append(result)
        return result

    _install(monkeypatch, [])
    monkeypatch.setattr(tasks, "publish_task", publish)
    monkeypatch.setattr(tasks, "post_task_pr_created_notification", lambda **kw: None)
    result, _ = _call(_cfg(on_gpu=True))
    # The tracking issue takes only the first line from the task status.
    assert results[0].to_json()["message"].splitlines()[0].count(change) == 1
    assert results[0].no_change and results[0].verify_verdict == "not_fixed"
    assert len(gh.deleted) == 1
    assert result.verify_verdict == "fixed"
    assert gh.created_pr["body"].count(change) == 1
    assert "Earlier" in gh.created_pr["body"]


def test_new_pr_records_the_verdict_that_let_it_publish(monkeypatch):
    result, gh = _commit("new_pr", verify.FIXED, monkeypatch)
    assert gh.created_pr is not None, "a fixed verdict must still open the PR"
    assert result.pr_number == 99
    assert result.verify_verdict == "fixed"
    assert result.to_json()["verify_verdict"] == "fixed"


def test_existing_pr_follow_up_records_the_verdict(monkeypatch):
    result, gh = _commit("existing_pr", verify.FIXED, monkeypatch)
    assert result.pr_number == 7
    assert result.verify_verdict == "fixed"


def test_a_failing_gate_still_records_its_verdict(monkeypatch):
    result, gh = _commit("new_pr", verify.NOT_FIXED, monkeypatch)
    assert gh.created_pr is None
    assert result.no_change
    assert result.verify_verdict == "not_fixed"


def test_no_gate_leaves_the_verdict_unset(monkeypatch):
    """`None` must keep meaning "the gate did not run" — that is the only way
    to tell a skipped gate from a passing one."""
    from reviewbot.clone_cache import FileChange

    monkeypatch.setattr(
        tasks, "post_task_pr_created_notification", lambda **_k: None, raising=False
    )
    gh = _VerdictGH()
    req = tasks.TaskRequest(
        owner="a", repo="b", base_ref="main", instruction="i", context="", mode="new_pr"
    )
    result = tasks._commit_changes(
        _full_cfg(),
        gh,
        req,
        changes=[FileChange(path="a.txt", status="M", content=b"x", mode="100644")],
        plan=tasks.TaskPlan(title="t", body="b", patch="p"),
        job_id="job12345",
        emit_fn=lambda *_a: None,
        verify=None,
    )
    assert result.verify_verdict is None


def test_recording_fixed_does_not_trigger_a_retry_round():
    """The rounds loop keys on `result.verify_verdict`, so populating it on the
    success path could have made every published job retry. It cannot: `fixed`
    is not in `_RETRYABLE`."""
    assert not verify.should_retry(verify.FIXED)
    assert not verify.should_retry(verify.ALREADY_PASSING)


# ── A gate that never ran is not a rejection ────────────────────────────────
# Job b228e033 (2026-08-31) committed a candidate, dispatched GPU verify, and
# was killed by TASK_RUNNER_TIMEOUT while the run sat queued for a runner. No
# code got to react, so the branch survived with no PR and no verdict. 5 of 79
# serge fix branches were orphaned that way.


def test_gate_did_not_run_covers_only_orchestration_verdicts():
    for v in (
        verify.TIMEOUT,
        verify.NO_RESULT,
        verify.DISPATCH_FAILED,
        verify.NO_TARGETS,
    ):
        assert verify.gate_did_not_run(v), v
    # `error` is the workflow RUNNING and reporting something unverifiable — a
    # real reason to refuse the patch, not an infrastructure miss.
    for v in (
        verify.FIXED,
        verify.NOT_FIXED,
        verify.BROKE_OTHERS,
        verify.ALREADY_PASSING,
        verify.ERROR,
    ):
        assert not verify.gate_did_not_run(v), v


def _commit_with_verdict(verdict, monkeypatch):
    from reviewbot.clone_cache import FileChange

    monkeypatch.setattr(
        tasks, "post_task_pr_created_notification", lambda **_k: None, raising=False
    )
    gh = _VerdictGH()
    req = tasks.TaskRequest(
        owner="acme",
        repo="widget",
        base_ref="main",
        instruction="fix",
        context="",
        mode="new_pr",
    )
    result = tasks._commit_changes(
        _full_cfg(),
        gh,
        req,
        changes=[FileChange(path="a.txt", status="M", content=b"x", mode="100644")],
        plan=tasks.TaskPlan(title="t", body="b", patch="p"),
        job_id="job12345",
        emit_fn=lambda *_a: None,
        verify=lambda parent, candidate: verify.VerifyOutcome(verdict=verdict),
    )
    return result, gh


def test_an_unjudged_verdict_keeps_the_branch_and_opens_no_pr(monkeypatch):
    result, gh = _commit_with_verdict(verify.TIMEOUT, monkeypatch)
    assert gh.created_pr is None, "an unverified patch must not enter the review queue"
    assert gh.deleted == [], "the branch is the only surviving artifact — keep it"
    assert result.branch, "the branch name must travel so the issue can link it"
    assert result.no_change
    assert result.verify_verdict == verify.TIMEOUT
    assert result.branch in result.message
    assert "UNVERIFIED" in result.message


def test_a_real_rejection_still_tears_the_branch_down(monkeypatch):
    result, gh = _commit_with_verdict(verify.NOT_FIXED, monkeypatch)
    assert gh.created_pr is None
    assert gh.deleted, "a judged-bad patch should not leave a branch behind"
    assert result.verify_verdict == verify.NOT_FIXED


def test_error_is_a_rejection_not_an_infrastructure_miss(monkeypatch):
    _result, gh = _commit_with_verdict(verify.ERROR, monkeypatch)
    assert gh.deleted, "`error` means the workflow ran and reported it"


def test_effective_poll_timeout_is_clamped_to_the_runner_budget():
    # 78 minutes into a 120-minute budget, the poll believed it had 60.
    t0 = budget.PROCESS_START
    budget.arm(7200, start=t0)
    out = tasks.effective_poll_timeout(3600, now=t0 + 78 * 60)
    assert out == 7200 - 78 * 60 - budget.WINDDOWN_SECONDS
    assert out < 3600


def test_effective_poll_timeout_passes_through_without_a_deadline():
    # Unarmed: the in-process worker and any local run are unbounded.
    assert tasks.effective_poll_timeout(3600) == 3600
    budget.arm(0)
    assert tasks.effective_poll_timeout(3600) == 3600
    budget.arm(None)
    assert tasks.effective_poll_timeout(3600) == 3600


def test_effective_poll_timeout_never_goes_negative():
    t0 = budget.PROCESS_START
    budget.arm(7200, start=t0)
    assert tasks.effective_poll_timeout(3600, now=t0 + 10_000) == 0


def test_the_runner_is_told_its_own_deadline():
    from reviewbot import launcher

    assert "task_runner_timeout" in launcher.RUNNER_CONFIG_FIELDS


# ── A killed runner must not be recorded as a free 0-turn bail ──────────────


def test_runner_lost_is_distinct_from_never_running_the_loop():
    from reviewbot.reviewer import (
        STOP_NO_LLM_TURNS,
        STOP_RUNNER_LOST,
        no_llm_session_record,
    )

    assert STOP_RUNNER_LOST != STOP_NO_LLM_TURNS
    assert no_llm_session_record()["stop_reason"] == STOP_NO_LLM_TURNS
    assert no_llm_session_record(STOP_RUNNER_LOST)["stop_reason"] == STOP_RUNNER_LOST
    # Counters stay zero either way; the stop_reason is what says whether zero
    # means "spent nothing" or "we do not know what it spent".
    assert no_llm_session_record(STOP_RUNNER_LOST)["turns"] == 0


def test_interactive_approval_is_only_offered_after_verification(monkeypatch):
    result, gh = _commit("new_pr", "fixed", monkeypatch, defer_pr=True)
    assert result.awaiting_approval
    assert result.verify_verdict == "fixed"
    assert gh.created_pr is None
    result, gh = _commit("new_pr", "not_fixed", monkeypatch, defer_pr=True)
    assert result.no_change
    assert not result.awaiting_approval
    assert gh.created_pr is None
    assert gh.deleted
