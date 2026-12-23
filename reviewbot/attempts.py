"""What a GPU-verify retry knows about the attempts before it.

Each retry round starts from a clean worktree and a new conversation. Until this
existed it was told "do not repeat the same change" without being shown the
change. On 2026-12-19 a blip_2 job fixed one test in round 1 and the other two
in round 2, then resubmitted its round-1 patch in round 3.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from .clone_cache import FileChange
from .expectation_keys import RULE_TEXT
from .verify import failure_changes


@dataclass(frozen=True)
class Attempt:
    """One candidate patch the GPU gate rejected."""

    number: int
    patch: str
    signature: str
    verdict: str
    # Targeted node-id -> did it pass with this patch applied.
    tests: dict[str, bool] = field(default_factory=dict)
    # Tests outside the group that this patch broke.
    broke: tuple[str, ...] = ()
    failure_changes: tuple[str, ...] = ()

    @classmethod
    def from_verdict(
        cls,
        *,
        number: int,
        patch: str,
        signature: str,
        verdict: str,
        detail: Optional[dict[str, Any]],
    ) -> "Attempt":
        """Read the per-test outcomes out of a ``verify-result.json``."""
        detail = detail or {}
        return cls(
            number=number,
            patch=patch,
            signature=signature,
            verdict=verdict,
            failure_changes=failure_changes(detail),
            tests={
                str(t["nodeid"]): t.get("patched") == "green"
                for t in detail.get("targeted") or []
                if isinstance(t, dict) and t.get("nodeid")
            },
            broke=tuple(
                str(t.get("nodeid") if isinstance(t, dict) else t)
                for t in detail.get("collateral_new_failures") or []
            ),
        )


def _content_key(change: FileChange) -> bytes:
    content = change.content or b""
    if change.path.endswith(".py"):
        try:
            return ast.dump(ast.parse(content)).encode()
        except (SyntaxError, ValueError):
            pass
    return content


def change_signature(changes: Iterable[FileChange]) -> str:
    """Identify a change by what it does: two patches that differ only in Python
    formatting or comments get the same signature. ``""`` for no changes."""
    digest = hashlib.sha256()
    empty = True
    for change in sorted(changes, key=lambda c: c.path):
        empty = False
        key = hashlib.sha256(_content_key(change)).hexdigest()
        digest.update(
            f"{change.status}\0{change.mode}\0{change.path}\0{key}\n".encode()
        )
    return "" if empty else digest.hexdigest()


def find_repeat(signature: str, attempts: Sequence[Attempt]) -> Optional[Attempt]:
    """The rejected attempt that made this same change, if there is one."""
    if not signature:
        return None
    return next((a for a in attempts if a.signature == signature), None)


def _outcomes(attempt: Attempt) -> list[str]:
    lines = [
        f"- `{nodeid}`: {'passed' if ok else 'still failed'}"
        for nodeid, ok in attempt.tests.items()
    ]
    lines += [f"- `{nodeid}`: newly broken" for nodeid in attempt.broke[:10]]
    return lines


def _clip_diff(patch: str, max_chars: int) -> str:
    if len(patch) <= max_chars:
        return patch
    return f"{patch[:max_chars]}\n[{len(patch) - max_chars} more characters not shown]"


def format_attempts(attempts: Sequence[Attempt], max_chars: int) -> str:
    """Markdown history of the rejected attempts, oldest first. ``max_chars``
    bounds the diffs, split evenly."""
    if not attempts:
        return ""
    per_diff = max_chars // len(attempts)
    lines = [
        "## Your earlier attempts at this failure (all rejected by GPU verification)",
        "",
        "Each attempt was applied on its own to the same base commit. None of them is "
        "in your checkout, so your new patch must contain everything it needs. Where "
        "an attempt made a test pass, reuse that part if it is still correct, and "
        "change only what failed.",
        "",
    ]
    for attempt in attempts:
        lines += [f"### Attempt {attempt.number}: `{attempt.verdict}`", ""]
        # Five backticks, so a diff that contains a markdown fence stays inside.
        lines += [*_outcomes(attempt), "", "`````diff"]
        lines += [_clip_diff(attempt.patch.rstrip(), per_diff), "`````", ""]
    return "\n".join(lines).rstrip()


def format_repeat_feedback(attempt: Attempt) -> str:
    """Sent back to the agent when its patch repeats a rejected attempt."""
    return "\n".join(
        [
            f"This patch makes the same change as attempt {attempt.number}, which GPU "
            f"verification already rejected (`{attempt.verdict}`). It was not run again. "
            "With that change applied:",
            "",
            *_outcomes(attempt),
            "",
            "Return a different change that fixes the tests that still failed without "
            "breaking the ones that passed. If you cannot find one, return an empty "
            "`edits` list and say why in `body`.",
        ]
    )


# How pytest closes a traceback: `path/to/file.py:363: AssertionError`.
_RAISED = re.compile(r"^\S+:\d+: (?:\w+\.)*(\w+)\s*$", re.MULTILINE)


def raised_exceptions(tracebacks: Mapping[str, str]) -> dict[str, str]:
    """Node-id -> the exception that ended the test. Tests whose traceback does
    not name one are left out."""
    raised = {node: _RAISED.findall(tb or "") for node, tb in tracebacks.items()}
    return {node: names[-1] for node, names in raised.items() if names}


def format_failure_change(before: Mapping[str, str], now: Mapping[str, str]) -> str:
    """Guidance for a retry whose earlier patch turned a crash into a failed
    assertion, or ``""``. Both arguments come from :func:`raised_exceptions`.

    The dispatcher picks its failure-mode guidance from the original failure, so
    without this the retry is still told how to fix an error that is gone. Four
    BLT jobs in December 2026 fixed an AttributeError, then searched the library
    for the cause of a rounding difference until the input-token cap.

    Out-of-memory failures are left alone: their guidance already covers this case
    and says to report the mismatch, not to change the expected values.
    """
    crashes = sorted(
        {
            before[node]
            for node, name in now.items()
            if name == "AssertionError"
            and before.get(node, "AssertionError")
            not in ("AssertionError", "OutOfMemoryError")
        }
    )
    if not crashes:
        return ""
    names = ", ".join(f"`{name}`" for name in crashes)
    return (
        "── The failure has changed since this task was written ──\n"
        f"An earlier patch got past the original {names}, and the test now fails on "
        "an assertion. Any failure-mode guidance above, and the triage note in the "
        "report, describe the original error only. Your patch must still fix that "
        "error. For the assertion that fails now:\n"
        "  - Compare the actual and expected values first. When every numeric "
        "difference is within about a percent of the largest expected value, that is "
        "normal between GPU generations and has no cause to find in the source. Do "
        "not search for one: record the new values as described below.\n"
        "  - A larger difference, a different shape or length, or generated text that "
        "repeats itself, changes language or ignores the input means the output is "
        "wrong. Never record it. Find the cause, or return no patch and say what "
        "looks broken.\n"
        "  - Copy new values from the report. If it does not show all the values you "
        "need, return no patch and say which are missing.\n"
        f"  - For the expected values: {RULE_TEXT}"
    )
