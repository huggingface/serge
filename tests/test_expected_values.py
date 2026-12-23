import types

from reviewbot import tasks
from reviewbot.clone_cache import FileChange
from reviewbot.expectation_guard import classify_patch
from reviewbot.expected_values import (
    Rewritten,
    is_value_only,
    rewritten_expectations,
)

PATH = "tests/models/foo/test_modeling_foo.py"

# The shape of transformers#52273: loading changes and so does the text.
OLD = """
class FooTest(unittest.TestCase):
    def test_generate(self):
        EXPECTED_TEXT = [
            "hello, world!",
            "tell me the story",
        ]
        prompts = ["[gMASK]<sop>hello", "[gMASK]<sop>tell me"]
        model = Foo.from_pretrained("org/foo", device_map=torch_device)
        self.assertEqual(EXPECTED_TEXT, run(model, prompts))

    def test_logits(self):
        expected = [0.1, -0.2]
        torch.testing.assert_close(run(), torch.tensor(expected), atol=1e-4, rtol=1e-4)
"""
MIXED = OLD.replace("device_map=torch_device", 'device_map="auto"').replace(
    '"hello, world!"', '"hello"'
)
CONVERTED = OLD.replace(
    "expected = [0.1, -0.2]",
    "expected = Expectations({(None, None): [0.1, -0.2], "
    '("cuda", 8): [0.1, -0.3]}).get_expectation()',
)


def _scopes(old, new, path=PATH):
    return [r.scope for r in rewritten_expectations({path: (old, new)})]


def test_mixed_patch_names_only_the_test_it_rewrote():
    (found,) = rewritten_expectations({PATH: (OLD, MIXED)})
    assert found.scope == "FooTest::test_generate"
    assert found.prompt_only == ("hello",)


def test_new_text_that_goes_beyond_the_prompt_is_not_prompt_only():
    new = MIXED.replace('"hello"', '"hello there"')
    assert rewritten_expectations({PATH: (OLD, new)})[0].prompt_only == ()


def test_loading_change_alone_rewrites_nothing():
    assert _scopes(OLD, OLD.replace("device_map=torch_device", "max_memory=m")) == []


def test_reformatting_and_comments_do_not_count():
    new = OLD.replace("[0.1, -0.2]", "[\n    0.1,  # first\n    -0.2,\n]")
    assert _scopes(OLD, new) == []


def test_sign_change_and_tolerance_count():
    assert _scopes(OLD, OLD.replace("-0.2", "0.2")) == ["FooTest::test_logits"]
    assert _scopes(OLD, OLD.replace("atol=1e-4", "atol=1e-2")) == [
        "FooTest::test_logits"
    ]


def test_same_value_moved_into_a_block_is_not_a_rewrite():
    new = OLD.replace(
        "[0.1, -0.2]",
        "Expectations({(None, None): [0.1, -0.2]}).get_expectation()",
    )
    assert _scopes(OLD, new) == []


def test_new_test_source_file_and_bad_syntax_are_skipped():
    added = OLD + "\n    def test_new(self):\n        self.assertEqual(f(), 3)\n"
    assert _scopes(OLD, added) == []
    assert _scopes(OLD, MIXED, path="src/transformers/foo.py") == []
    assert _scopes(OLD, "def (:") == []
    assert _scopes(None, OLD) == []


def test_covers():
    node = f"{PATH}::FooTest::test_generate"
    assert Rewritten(PATH, "FooTest::test_generate").covers(node)
    assert Rewritten(PATH, "FooTest::test_generate").covers(node + "[eager-1]")
    assert not Rewritten(PATH, "FooTest::test_generate").covers(node + "_long")
    assert not Rewritten("tests/other.py", "").covers(node)
    # Class attributes and shared helpers reach every test in the class.
    assert Rewritten(PATH, "FooTest").covers(node)
    assert Rewritten(PATH, "FooTest::check_output").covers(node)
    assert not Rewritten(PATH, "BarTest::check_output").covers(node)
    # Module-level values and helpers reach every test in the file.
    assert Rewritten(PATH, "").covers(node)
    assert Rewritten(PATH, "check_output").covers(node)


def _import(src):
    return "from transformers.testing_utils import Expectations\n" + src


def test_conversion_is_value_only_and_mixed_is_not():
    assert is_value_only({PATH: (_import(OLD), _import(CONVERTED))})
    assert not is_value_only({PATH: (OLD, MIXED)})
    assert not is_value_only({})


# --- the PR claim ---------------------------------------------------------


def _run(old, new, *, enabled=True, get=None, files=()):
    log = []
    cfg = types.SimpleNamespace(task_claim_per_test=enabled)
    gh = types.SimpleNamespace(get_file_contents=get or (lambda *a, **k: old))
    req = tasks.TaskRequest(
        owner="o",
        repo="r",
        base_ref="main",
        instruction="",
        context="",
        test_links={
            f"{PATH}::FooTest::test_generate": "",
            f"{PATH}::FooTest::test_logits": "",
        },
    )
    changes = [FileChange(path=PATH, status="M", content=new.encode(), mode="100644")]
    patch = f"--- a/{PATH}\n+++ b/{PATH}\n@@ -1 +1 @@\n-a = old\n+a = new\n"
    c = classify_patch(patch, changed_files=[PATH, *files])
    rewritten = tasks._rewritten_values(
        cfg, gh, req, changes, c, lambda kind, text: log.append(text)
    )
    footer = tasks._verification_footer(
        "https://run",
        None,
        classification=c,
        rewritten=rewritten,
        targets=tasks._failing_node_ids(req),
    )
    return footer, log


def test_mixed_patch_loses_the_full_claim_and_lists_each_test():
    footer, log = _run(OLD, MIXED)
    assert "✅ Verified on GPU" not in footer
    assert f"New expected values: `{PATH}::FooTest::test_generate`" in footer
    assert f"Expected values unchanged: `{PATH}::FooTest::test_logits`" in footer
    assert "expects only its own prompt (`hello`)" in footer
    assert "https://run" in footer
    assert any("only the prompt" in line for line in log)


def test_flag_off_keeps_the_old_claim():
    footer, _ = _run(OLD, MIXED, enabled=False)
    assert "### ✅ Verified on GPU" in footer


def test_conversion_reads_as_expectation_only():
    footer, _ = _run(_import(OLD), _import(CONVERTED))
    assert "Not verified — this patch changed the expectation" in footer


def test_conversion_next_to_a_source_change_is_only_partly_verified():
    footer, _ = _run(
        _import(OLD), _import(CONVERTED), files=["src/transformers/foo.py"]
    )
    assert "Partly verified" in footer


def test_unchanged_expectations_keep_the_full_claim():
    footer, _ = _run(OLD, OLD.replace("device_map=torch_device", "max_memory=m"))
    assert "### ✅ Verified on GPU" in footer


def test_unreadable_base_file_never_costs_the_pr():
    def boom(*args, **kwargs):
        raise RuntimeError("502")

    footer, log = _run(OLD, MIXED, get=boom)
    assert "### ✅ Verified on GPU" in footer
    assert any("Could not compare" in line for line in log)
