"""Decide whether a fix PR is an auto-merge candidate, and how to mark it.

Plan: ``docs/plans/serge-auto-merge-2026-12-16.md`` in the playbooks repo. serge
only *labels* a candidate; a separate sweeper merges it after a 7-day objection
window and re-checks everything here against the merge-time diff, so this module
is one of two gates, not the only one.

The class is narrow on purpose. It is the one maintainers already merge without
discussion: a value update on the CI runner's ``("cuda", 8)`` key (3 of 3
clean in Sept-Oct 2026: #48515, #49068, #49076; then #48838, #48882, #48945,
#49040, merged on 2026-10-19 after a maintainer re-ran each). Everything else is
left to a human:

* the dispatcher must opt in (``auto_merge`` in the ``/tasks`` payload). It knows
  the failure category and whether another open PR targets the same tests, which
  serge does not;
* the patch touches only ``tests/``, and nothing outside an ``Expectations``
  block but the conversion glue
  (:func:`reviewbot.expectation_keys.changes_outside_blocks`). Not
  ``classify_patch().expectation_only``: that reads an added ``("cuda", 8):``
  key line as code, and called #48838, #48882 and #49076 code changes;
* :func:`reviewbot.expectation_keys.expectation_key_problems`, run with
  ``expectation_only=True``, found nothing, soft or hard;
* at least one runner key is written, and every one is either numbers that
  moved by at most :data:`MAX_DRIFT` of their scale, or text that already
  appears verbatim under another key of the same block (the nemotron case,
  #48945). New text that exists nowhere is a judgement call, not drift;
* the GPU verify verdict is ``fixed``, which already means the targeted tests
  failed at the base commit and passed with the patch (``already_passing`` is
  its own verdict).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .expectation_keys import (
    RunnerChange,
    _strings,
    changes_outside_blocks,
    expectation_key_problems,
    runner_key_changes,
)

LABEL = "auto-merge-candidate"
TITLE_TAG = "[eligible for auto-merge]"
RULE_VERSION = "v1"
WINDOW = timedelta(days=7)
# Stricter than expectation_keys.MAX_RUNNER_DRIFT (5%, sized to let a human
# judge bf16 logits near zero, #49068 at 3.6%). Unreviewed merges stay inside
# the ~1% band maintainers called hardware drift.
MAX_DRIFT = 0.01
MARKER_PREFIX = "<!-- serge-automerge:"


@dataclass
class Eligibility:
    eligible: bool
    reasons: list[str] = field(default_factory=list)  # why not, when not
    max_drift: float | None = None
    changes: int = 0


def _text_matches_sibling(change: RunnerChange) -> bool:
    after = _strings(change.after)
    return any(
        v == change.after or (after and _strings(v) == after)
        for v in change.siblings.values()
    )


def check(
    *,
    opted_in: bool,
    outside_changes: list[str] | None,
    changed_files: list[str],
    expectation_problems: list[str],
    runner_changes: list[RunnerChange] | None,
    verify_verdict: str | None,
) -> Eligibility:
    """Every reason the PR is *not* a candidate; eligible when there are none."""
    reasons: list[str] = []
    if not opted_in:
        reasons.append("the dispatcher did not ask for auto-merge")
    if outside_changes is None:
        reasons.append("a changed test file does not parse")
    elif outside_changes:
        reasons.append(
            f"the patch changes code outside Expectations: `{outside_changes[0][:80]}`"
        )
    outside = [p for p in changed_files if not p.startswith("tests/")]
    if outside or not changed_files:
        reasons.append("the patch touches files outside tests/")
    if expectation_problems:
        reasons.append("the expectation change is not in the maintainer shape")
    if verify_verdict != "fixed":
        reasons.append(f"GPU verify verdict is {verify_verdict!r}, not 'fixed'")

    drifts: list[float] = []
    if not runner_changes:
        reasons.append("no runner-key value is written")
    else:
        for c in runner_changes:
            if c.is_text:
                if not _text_matches_sibling(c):
                    reasons.append(
                        f"{c.where}: new text that no other key already holds"
                    )
                continue
            d = c.drift()
            if d is None:
                reasons.append(f"{c.where}: a numeric value with nothing to compare")
            elif d > MAX_DRIFT:
                reasons.append(f"{c.where}: values move {d:.1%}, above {MAX_DRIFT:.0%}")
            else:
                drifts.append(d)
    return Eligibility(
        eligible=not reasons,
        reasons=reasons,
        max_drift=max(drifts) if drifts else None,
        changes=len(runner_changes or []),
    )


def evaluate(
    *,
    opted_in: bool,
    files: dict[str, tuple[str | None, str | None]],
    verify_verdict: str | None,
) -> Eligibility:
    """:func:`check` from the two versions of every changed file (``None`` for
    a side that does not exist). A new or deleted file is never a candidate:
    both sides are needed to say what changed."""
    outside: list[str] | None = []
    problems: list[str] = []
    changes: list[RunnerChange] | None = []
    for path, (old, new) in files.items():
        if old is None or new is None:
            outside = None
            continue
        if not path.endswith(".py"):
            if outside is not None:
                outside.append(f"non-Python file {path}")
            continue
        problems += expectation_key_problems(path, old, new, expectation_only=True)
        oc = changes_outside_blocks(old, new)
        outside = None if oc is None or outside is None else outside + oc
        rc = runner_key_changes(path, old, new)
        changes = None if rc is None or changes is None else changes + rc
    return check(
        opted_in=opted_in,
        outside_changes=outside,
        changed_files=list(files),
        expectation_problems=problems,
        runner_changes=changes,
        verify_verdict=verify_verdict,
    )


def tagged_title(title: str) -> str:
    return title if TITLE_TAG in title else f"{title} {TITLE_TAG}"


def merge_after(now: datetime) -> datetime:
    return (now + WINDOW).astimezone(timezone.utc).replace(microsecond=0)


def marker(eligible_at: datetime) -> str:
    """Body marker the sweeper reads. The head SHA is not known until the
    commit exists, so the sweeper pins the head it first sees against the PR's
    ``eligible_at`` and disqualifies on any later push."""
    at = eligible_at.astimezone(timezone.utc).replace(microsecond=0).isoformat()
    return f"{MARKER_PREFIX} {RULE_VERSION} eligible-at={at} -->"


def body_section(result: Eligibility, eligible_at: datetime) -> str:
    drift = (
        f" Numbers move by at most {result.max_drift:.2%} of their scale."
        if result.max_drift is not None
        else ""
    )
    when = merge_after(eligible_at).strftime("%Y-%m-%d")
    return (
        "## Auto-merge\n\n"
        f'This PR only re-records the CI runner\'s `("cuda", 8)` expected values '
        f"({result.changes} entr{'y' if result.changes == 1 else 'ies'}).{drift} "
        f"Unless someone comments, requests changes, pushes, or removes the "
        f"`{LABEL}` label, it will be merged on or after **{when}**.\n\n"
        + marker(eligible_at)
    )


def labelling_comment(eligible_at: datetime) -> str:
    when = merge_after(eligible_at).strftime("%Y-%m-%d")
    return (
        f"This PR is an **auto-merge candidate** ({RULE_VERSION}): it only updates "
        f'the CI runner\'s `("cuda", 8)` expected values, serge reproduced the '
        f"failure on an A10G, and the patched test passed on every run.\n\n"
        f"It will be merged on or after **{when}** unless someone comments, "
        f"requests changes, pushes to the branch, or removes the `{LABEL}` label. "
        "Any of those hands it back to normal review."
    )
