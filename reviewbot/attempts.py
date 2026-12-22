"""What a GPU-verify retry knows about the attempts before it.

Each retry round starts from a clean worktree and a new conversation. Until this
existed it was told "do not repeat the same change" without being shown the
change. On 2026-12-19 a blip_2 job fixed one test in round 1 and the other two
in round 2, then resubmitted its round-1 patch in round 3.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from .clone_cache import FileChange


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
