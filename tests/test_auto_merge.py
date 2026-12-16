"""reviewbot/auto_merge.py: which fix PRs are auto-merge candidates.

The positive cases are shaped after the serge PRs maintainers merged unchanged
(#48838, #48882, #48945, #49040); the negative ones after PRs that merged wrong,
were reverted, or needed a human (#48580, #49068, #49143, #47697, #49336).
"""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from reviewbot import auto_merge, tasks
from reviewbot.clone_cache import FileChange
from reviewbot.expectation_keys import changes_outside_blocks, runner_key_changes
from reviewbot.tasks import TaskPlan, TaskRequest, build_task_request
from reviewbot.verify import VerifyOutcome
from test_tasks import _FakeGH, _make_cfg

PATH = "tests/models/m/test_modeling_m.py"

ADD_RUNNER_KEY_OLD = """\
from transformers.testing_utils import Expectations


def test_logits():
    expected = Expectations(
        {
            (None, None): torch.tensor([0.9990, 0.1950, -0.4380]),
        }
    ).get_expectation()
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
"""
# #48838: a runner key next to the generic value, 0.02% drift.
ADD_RUNNER_KEY_NEW = ADD_RUNNER_KEY_OLD.replace(
    "            (None, None): torch.tensor([0.9990, 0.1950, -0.4380]),\n",
    "            (None, None): torch.tensor([0.9990, 0.1950, -0.4380]),\n"
    '            ("cuda", 8): torch.tensor([0.9988, 0.1952, -0.4381]),\n',
)

TEXT_OLD = """\
def test_generate():
    EXPECTED = Expectations(
        {
            ("cuda", 7): "Hello, my dog is cute",
            ("rocm", None): "Hello, my dog is cute",
        }
    ).get_expectation()
    assert text == EXPECTED
"""
# #48945: the new runner text already exists under another key.
TEXT_SIBLING_NEW = TEXT_OLD.replace(
    '            ("cuda", 7): "Hello, my dog is cute",\n',
    '            ("cuda", 7): "Hello, my dog is cute",\n'
    '            ("cuda", 8): "Hello, my dog is cute",\n',
)
TEXT_NOVEL_NEW = TEXT_OLD.replace(
    '            ("cuda", 7): "Hello, my dog is cute",\n',
    '            ("cuda", 7): "Hello, my dog is cute",\n'
    '            ("cuda", 8): "Hello, my cat is cute",\n',
)

XPU_OLD = """\
def test_boxes():
    expected = Expectations(
        {
            ("xpu", 3): torch.tensor([1.0000, 2.0000, 3.0000]),
        }
    ).get_expectation()
"""
# #49040: an A10 key in a block of other vendors' keys, matching XPU.
XPU_NEW = XPU_OLD.replace(
    '            ("xpu", 3): torch.tensor([1.0000, 2.0000, 3.0000]),\n',
    '            ("xpu", 3): torch.tensor([1.0000, 2.0000, 3.0000]),\n'
    '            ("cuda", (8, 6)): torch.tensor([1.0005, 2.0000, 3.0000]),\n',
)


def _evaluate(old: str, new: str, *, path: str = PATH, verdict: str = "fixed"):
    return auto_merge.evaluate(
        opted_in=True, files={path: (old, new)}, verify_verdict=verdict
    )


class EligibleTests(unittest.TestCase):
    def test_runner_key_beside_generic_value(self):
        result = _evaluate(ADD_RUNNER_KEY_OLD, ADD_RUNNER_KEY_NEW)
        self.assertTrue(result.eligible, result.reasons)
        self.assertLess(result.max_drift, 0.001)

    def test_text_that_a_sibling_already_holds(self):
        result = _evaluate(TEXT_OLD, TEXT_SIBLING_NEW)
        self.assertTrue(result.eligible, result.reasons)

    def test_new_runner_key_compared_against_the_closest_sibling(self):
        result = _evaluate(XPU_OLD, XPU_NEW)
        self.assertTrue(result.eligible, result.reasons)


class NotEligibleTests(unittest.TestCase):
    def test_new_text_is_a_judgement_call(self):
        result = _evaluate(TEXT_OLD, TEXT_NOVEL_NEW)
        self.assertFalse(result.eligible)
        self.assertIn("new text", " ".join(result.reasons))

    def test_drift_above_one_percent(self):
        # #49068 moved 3.6%: accepted by a human, not unreviewed.
        new = ADD_RUNNER_KEY_NEW.replace("0.9988, 0.1952", "0.9700, 0.1952")
        result = _evaluate(ADD_RUNNER_KEY_OLD, new)
        self.assertFalse(result.eligible)
        self.assertIn("above 1%", " ".join(result.reasons))

    def test_overwriting_the_generic_key(self):
        # #48580: a broad key overwritten merged with a wrong value.
        new = ADD_RUNNER_KEY_OLD.replace("0.9990", "0.9980")
        result = _evaluate(ADD_RUNNER_KEY_OLD, new)
        self.assertFalse(result.eligible)

    def test_loosened_tolerance(self):
        new = ADD_RUNNER_KEY_NEW.replace("rtol=1e-4", "rtol=1e-3")
        result = _evaluate(ADD_RUNNER_KEY_OLD, new)
        self.assertFalse(result.eligible)

    def test_test_code_change(self):
        # #47697: any code outside a block, even one line.
        new = ADD_RUNNER_KEY_NEW.replace(
            "def test_logits():\n", "def test_logits():\n    model.eval()\n"
        )
        result = _evaluate(ADD_RUNNER_KEY_OLD, new)
        self.assertFalse(result.eligible)
        self.assertIn("outside Expectations", " ".join(result.reasons))

    def test_source_file(self):
        result = _evaluate(
            ADD_RUNNER_KEY_OLD, ADD_RUNNER_KEY_NEW, path="src/transformers/x.py"
        )
        self.assertFalse(result.eligible)

    def test_new_file(self):
        result = auto_merge.evaluate(
            opted_in=True, files={PATH: (None, "x = 1\n")}, verify_verdict="fixed"
        )
        self.assertFalse(result.eligible)

    def test_verdict_must_be_fixed(self):
        for verdict in ("already_passing", "not_fixed", None):
            result = _evaluate(ADD_RUNNER_KEY_OLD, ADD_RUNNER_KEY_NEW, verdict=verdict)
            self.assertFalse(result.eligible, verdict)

    def test_dispatcher_must_opt_in(self):
        result = auto_merge.evaluate(
            opted_in=False,
            files={PATH: (ADD_RUNNER_KEY_OLD, ADD_RUNNER_KEY_NEW)},
            verify_verdict="fixed",
        )
        self.assertFalse(result.eligible)

    def test_no_runner_key_written(self):
        new = ADD_RUNNER_KEY_OLD.replace("# unused", "")
        result = _evaluate(ADD_RUNNER_KEY_OLD, new + "\n")
        self.assertFalse(result.eligible)


class HelperTests(unittest.TestCase):
    def test_conversion_glue_is_not_a_code_change(self):
        old = "def test():\n    expected = torch.tensor([1.0])\n"
        new = (
            "from transformers.testing_utils import Expectations\n\n\n"
            "def test():\n    expected = Expectations(\n        {\n"
            "            (None, None): torch.tensor([1.0]),\n"
            '            ("cuda", 8): torch.tensor([1.001]),\n'
            "        }\n    ).get_expectation()\n"
        )
        self.assertEqual(changes_outside_blocks(old, new), [])
        (change,) = runner_key_changes(PATH, old, new)
        self.assertAlmostEqual(change.drift(), 0.001)

    def test_title_tag_is_added_once(self):
        once = auto_merge.tagged_title("[serge] Fix x")
        self.assertEqual(once, "[serge] Fix x [eligible for auto-merge]")
        self.assertEqual(auto_merge.tagged_title(once), once)

    def test_marker_and_date(self):
        at = datetime(2026, 12, 16, 10, 30, tzinfo=timezone.utc)
        result = _evaluate(ADD_RUNNER_KEY_OLD, ADD_RUNNER_KEY_NEW)
        section = auto_merge.body_section(result, at)
        self.assertIn("2026-12-23", section)
        self.assertIn(
            "<!-- serge-automerge: v1 eligible-at=2026-12-16T10:30:00+00:00 -->",
            section,
        )


class _LabelGH(_FakeGH):
    def __init__(self, files, **kw):
        super().__init__(**kw)
        self._files = files
        self.labels = []
        self.comments = []

    def get_file_contents(self, owner, repo, path, ref=None):
        return self._files.get(path)

    def add_labels(self, owner, repo, number, labels):
        self.labels.append((number, list(labels)))
        return True

    def post_issue_comment(self, owner, repo, number, body):
        self.comments.append((number, body))
        return {}


def _publish(*, cfg_flag=True, opted_in=True, verdict="fixed", new=ADD_RUNNER_KEY_NEW):
    gh = _LabelGH({PATH: ADD_RUNNER_KEY_OLD})
    req = TaskRequest(
        owner="huggingface",
        repo="transformers",
        base_ref="main",
        instruction="fix",
        context="",
        slack_notify_pr_created=False,
        auto_merge=opted_in,
    )
    result = tasks._commit_changes(
        _make_cfg(task_auto_merge_label=cfg_flag),
        gh,
        req,
        changes=[FileChange("M", PATH, new.encode(), "100644")],
        plan=TaskPlan(title="[serge] Fix m", body="b", patch=""),
        job_id="abcdef1234",
        emit_fn=lambda kind, text: None,
        verify=lambda base, cand: VerifyOutcome(verdict=verdict),
    )
    return gh, result


class PublishTests(unittest.TestCase):
    def test_candidate_is_tagged_marked_labelled_and_commented(self):
        gh, result = _publish()
        self.assertEqual(result.pr_number, 99)
        self.assertTrue(gh.created_pr["title"].endswith(auto_merge.TITLE_TAG))
        self.assertIn(auto_merge.MARKER_PREFIX, gh.created_pr["body"])
        self.assertEqual(gh.labels, [(99, [auto_merge.LABEL])])
        self.assertEqual(len(gh.comments), 1)

    def test_flag_off_opens_an_ordinary_pr(self):
        gh, _ = _publish(cfg_flag=False)
        self.assertNotIn(auto_merge.TITLE_TAG, gh.created_pr["title"])
        self.assertNotIn(auto_merge.MARKER_PREFIX, gh.created_pr["body"])
        self.assertEqual(gh.labels, [])

    def test_not_opted_in_opens_an_ordinary_pr(self):
        gh, _ = _publish(opted_in=False)
        self.assertEqual(gh.labels, [])

    def test_ineligible_patch_opens_an_ordinary_pr(self):
        gh, _ = _publish(new=ADD_RUNNER_KEY_NEW.replace("rtol=1e-4", "rtol=1e-2"))
        self.assertNotIn(auto_merge.TITLE_TAG, gh.created_pr["title"])
        self.assertEqual(gh.labels, [])
        self.assertEqual(gh.comments, [])

    def test_read_error_fails_closed(self):
        gh = _LabelGH({})

        def boom(*a, **kw):
            raise RuntimeError("api down")

        gh.get_file_contents = boom
        req = TaskRequest(
            owner="o",
            repo="r",
            base_ref="main",
            instruction="i",
            context="",
            slack_notify_pr_created=False,
            auto_merge=True,
        )
        tasks._commit_changes(
            _make_cfg(task_auto_merge_label=True),
            gh,
            req,
            changes=[FileChange("M", PATH, ADD_RUNNER_KEY_NEW.encode(), "100644")],
            plan=TaskPlan(title="t", body="b", patch=""),
            job_id="abcdef1234",
            emit_fn=lambda kind, text: None,
            verify=lambda base, cand: VerifyOutcome(verdict="fixed"),
        )
        self.assertEqual(gh.labels, [])
        self.assertNotIn(auto_merge.MARKER_PREFIX, gh.created_pr["body"])


class RequestTests(unittest.TestCase):
    def test_auto_merge_defaults_off(self):
        req = build_task_request({"instruction": "x"}, owner="a", repo="b")
        self.assertFalse(req.auto_merge)

    def test_auto_merge_must_be_a_boolean(self):
        with self.assertRaises(tasks.TaskError):
            build_task_request(
                {"instruction": "x", "auto_merge": "true"}, owner="a", repo="b"
            )


if __name__ == "__main__":
    unittest.main()
