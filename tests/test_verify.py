import io
import json
import zipfile

from reviewbot import verify


def _zip_with(result: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("verify-result.json", json.dumps(result))
    return buf.getvalue()


class FakeGH:
    def __init__(self, *, runs=None, artifacts=None, zip_bytes=None, dispatch_exc=None):
        self.dispatched = []
        self._runs = runs or []
        self._artifacts = artifacts or []
        self._zip = zip_bytes
        self._dispatch_exc = dispatch_exc

    def dispatch_workflow(self, owner, repo, wf, *, ref, inputs):
        if self._dispatch_exc is not None:
            raise self._dispatch_exc
        self.dispatched.append((owner, repo, wf, ref, inputs))

    def list_workflow_runs(self, owner, repo, wf, *, event=None, per_page=30):
        return self._runs

    def list_run_artifacts(self, owner, repo, run_id):
        return self._artifacts

    def download_artifact_zip(self, owner, repo, artifact_id):
        return self._zip


WHISPER = "tests/models/whisper/test_modeling_whisper.py"
CLS = "WhisperModelIntegrationTests"
BLOCK = [
    f"- `{WHISPER}::{CLS}::test_small_token_timestamp_generation` [multi-gpu] (output_mismatch, seen 7/7)",
    f"- `{WHISPER}::{CLS}::test_tiny_generation` [multi-gpu] (output_mismatch)",
]


class Clock:
    def __init__(self, seq):
        self.seq = list(seq)
        self.i = 0

    def __call__(self):
        v = self.seq[min(self.i, len(self.seq) - 1)]
        self.i += 1
        return v


# ---- extract_verify_targets --------------------------------------------------


def test_extract_targets_nodeids_model_multi_gpu():
    nodeids, model, machine = verify.extract_verify_targets(BLOCK, "default-mt")
    assert nodeids == [
        f"{WHISPER}::{CLS}::test_small_token_timestamp_generation",
        f"{WHISPER}::{CLS}::test_tiny_generation",
    ]
    assert model == "whisper"
    assert machine == "aws-g5-12xlarge-cache"


def test_extract_targets_single_gpu():
    block = [f"- `{WHISPER}::{CLS}::test_x` [single-gpu] (other)"]
    _, _, machine = verify.extract_verify_targets(block, "default-mt")
    assert machine == "aws-g5-4xlarge-cache"


def test_extract_targets_no_tag_uses_default():
    block = [f"- `{WHISPER}::{CLS}::test_x` (output_mismatch)"]
    _, _, machine = verify.extract_verify_targets(block, "default-mt")
    assert machine == "default-mt"


def test_extract_targets_ignores_non_nodeid_backticks():
    block = ["- `output_mismatch` some prose", "  - `not a nodeid`"]
    nodeids, model, _ = verify.extract_verify_targets(block, "mt")
    assert nodeids == []
    assert model == ""


# ---- parse_verify_result_zip -------------------------------------------------


def test_parse_zip_roundtrip():
    data = verify.parse_verify_result_zip(_zip_with({"verdict": "fixed"}))
    assert data == {"verdict": "fixed"}


def test_parse_zip_bad_bytes():
    assert verify.parse_verify_result_zip(b"not a zip") is None


# ---- run_gpu_verify ----------------------------------------------------------


def _run(gh, **overrides):
    kwargs = dict(
        owner="huggingface",
        repo="transformers",
        base_sha="base",
        commit_sha="cand",
        block_lines=BLOCK,
        correlation_id="corr-123",
        workflow_file="serge-verify-caller.yml",
        ref="main",
        default_machine_type="aws-g5-12xlarge-cache",
        run_collateral=False,
        transformersci_ref="main",
        poll_timeout=100,
        poll_interval=0,
        sleep=lambda _s: None,
        monotonic=Clock([0, 0]),
    )
    kwargs.update(overrides)
    return verify.run_gpu_verify(gh, **kwargs)


def test_run_verify_fixed():
    gh = FakeGH(
        runs=[
            {
                "id": 5,
                "name": "serge verify whisper [corr-123]",
                "status": "completed",
                "html_url": "u",
            }
        ],
        artifacts=[{"id": 9, "name": "serge-verify-result-aws-g5-12xlarge-cache"}],
        zip_bytes=_zip_with({"verdict": "fixed", "tracebacks": {}}),
    )
    out = _run(gh)
    assert out.is_fixed
    assert out.run_url == "u"
    # dispatched with the parsed node-ids + model
    (_o, _r, wf, ref, inputs) = gh.dispatched[0]
    assert wf == "serge-verify-caller.yml" and ref == "main"
    assert inputs["model"] == "whisper"
    assert inputs["correlation_id"] == "corr-123"
    assert "test_tiny_generation" in inputs["test_nodeids"]


def test_run_verify_not_fixed_passes_through_tracebacks():
    gh = FakeGH(
        runs=[
            {"id": 5, "name": "x [corr-123]", "status": "completed", "html_url": "u"}
        ],
        artifacts=[{"id": 9, "name": "serge-verify-result-x"}],
        zip_bytes=_zip_with({"verdict": "not_fixed", "tracebacks": {"t": "boom"}}),
    )
    out = _run(gh)
    assert out.verdict == "not_fixed"
    assert out.tracebacks == {"t": "boom"}


def test_run_verify_no_targets_skips_dispatch():
    gh = FakeGH()
    out = _run(gh, block_lines=["- no node ids here"])
    assert out.verdict == verify.NO_TARGETS
    assert gh.dispatched == []


def test_run_verify_dispatch_failed():
    gh = FakeGH(dispatch_exc=RuntimeError("403 no actions:write"))
    out = _run(gh)
    assert out.verdict == verify.DISPATCH_FAILED
    assert "403" in out.detail


def test_run_verify_timeout_when_run_never_completes():
    gh = FakeGH(
        runs=[
            {"id": 5, "name": "x [corr-123]", "status": "in_progress", "html_url": "u"}
        ]
    )
    # deadline = 0 + 1; enter once (t=0), then t=100 exits the loop still in_progress
    out = _run(gh, poll_timeout=1, monotonic=Clock([0, 0, 100]))
    assert out.verdict == verify.TIMEOUT
    assert out.run_url == "u"


def test_run_verify_no_result_artifact():
    gh = FakeGH(
        runs=[
            {"id": 5, "name": "x [corr-123]", "status": "completed", "html_url": "u"}
        ],
        artifacts=[],
    )
    # The verdict never appears: fetch loop runs until monotonic passes the fetch
    # deadline (a big jump here), then falls open to no_result.
    out = _run(gh, poll_timeout=1, monotonic=Clock([0, 0, 0, 10_000]))
    assert out.verdict == verify.NO_RESULT


def test_run_verify_retries_artifact_past_old_window():
    # Regression for the ~3-min prod listing lag: the artifact stays invisible for
    # far longer than the old fixed 6-attempt (150s) window, then appears. serge
    # must keep polling against the remaining budget rather than bail no_result.
    class VeryLateArtifactGH(FakeGH):
        def __init__(self, **kw):
            super().__init__(**kw)
            self._calls = 0

        def list_run_artifacts(self, owner, repo, run_id):
            self._calls += 1
            if self._calls < 20:  # empty well past the old 6-attempt window
                return []
            return [{"id": 9, "name": "serge-verify-result-x"}]

    gh = VeryLateArtifactGH(
        runs=[
            {"id": 5, "name": "x [corr-123]", "status": "completed", "html_url": "u"}
        ],
        zip_bytes=_zip_with({"verdict": "reproduced", "tracebacks": {"t": "boom"}}),
    )
    out = _run_repro(gh)
    assert out.verdict == verify.REPRODUCED
    assert gh._calls == 20  # kept polling far beyond the old 6-attempt cap


def test_run_verify_retries_late_artifact():
    # The artifact list is empty on the first two polls (GitHub still finalizing)
    # and populated on the third — serge must retry rather than report no_result.
    class LateArtifactGH(FakeGH):
        def __init__(self, **kw):
            super().__init__(**kw)
            self._calls = 0

        def list_run_artifacts(self, owner, repo, run_id):
            self._calls += 1
            if self._calls < 3:
                return []
            return [{"id": 9, "name": "serge-verify-result-x"}]

    gh = LateArtifactGH(
        runs=[
            {"id": 5, "name": "x [corr-123]", "status": "completed", "html_url": "u"}
        ],
        zip_bytes=_zip_with({"verdict": "reproduced", "tracebacks": {"t": "boom"}}),
    )
    out = _run_repro(gh)
    assert out.verdict == verify.REPRODUCED
    assert gh._calls == 3  # succeeded on the third fetch, not on the first


def test_run_verify_correlation_id_mismatch_times_out():
    # A concurrent run for a different task must not be picked up.
    gh = FakeGH(
        runs=[
            {"id": 5, "name": "serge verify whisper [other-id]", "status": "completed"}
        ]
    )
    out = _run(gh, poll_timeout=1, monotonic=Clock([0, 0, 100]))
    assert out.verdict == verify.TIMEOUT


# ---- run_gpu_reproduce -------------------------------------------------------


def _run_repro(gh, **overrides):
    kwargs = dict(
        owner="huggingface",
        repo="transformers",
        base_sha="base",
        block_lines=BLOCK,
        correlation_id="corr-123",
        workflow_file="serge-verify-caller.yml",
        ref="main",
        default_machine_type="aws-g5-12xlarge-cache",
        transformersci_ref="main",
        poll_timeout=100,
        poll_interval=0,
        sleep=lambda _s: None,
        monotonic=Clock([0, 0]),
    )
    kwargs.update(overrides)
    return verify.run_gpu_reproduce(gh, **kwargs)


def test_run_reproduce_reproduced_dispatches_mode_and_no_commit():
    gh = FakeGH(
        runs=[
            {"id": 5, "name": "x [corr-123]", "status": "completed", "html_url": "u"}
        ],
        artifacts=[{"id": 9, "name": "serge-verify-result-x"}],
        zip_bytes=_zip_with(
            {"verdict": "reproduced", "tracebacks": {"t": "RuntimeError"}}
        ),
    )
    out = _run_repro(gh)
    assert out.verdict == verify.REPRODUCED
    assert out.tracebacks == {"t": "RuntimeError"}
    # dispatched in reproduce mode, with no candidate commit.
    (_o, _r, _wf, _ref, inputs) = gh.dispatched[0]
    assert inputs["mode"] == "reproduce"
    assert "commit_sha" not in inputs
    assert inputs["run_collateral"] == "false"
    assert "test_tiny_generation" in inputs["test_nodeids"]


def test_run_reproduce_not_reproduced_passthrough():
    gh = FakeGH(
        runs=[{"id": 5, "name": "x [corr-123]", "status": "completed"}],
        artifacts=[{"id": 9, "name": "serge-verify-result-x"}],
        zip_bytes=_zip_with({"verdict": "not_reproduced", "tracebacks": {}}),
    )
    assert _run_repro(gh).verdict == verify.NOT_REPRODUCED


def test_run_reproduce_no_targets_skips_dispatch():
    gh = FakeGH()
    out = _run_repro(gh, block_lines=["- no node ids here"])
    assert out.verdict == verify.NO_TARGETS
    assert gh.dispatched == []


def test_run_reproduce_dispatch_failed():
    gh = FakeGH(dispatch_exc=RuntimeError("no actions:write"))
    assert _run_repro(gh).verdict == verify.DISPATCH_FAILED


# ---- groups whose tests are not under tests/models/<model>/ ------------------

# `tests/generation/test_utils.py` has no model folder, so extract_verify_targets
# returns model="". Sending that empty string is a hard 422 from GitHub
# ("Required input 'model' not provided"), which broke both dispatches for this
# group on the 2026-08-16 nightly.
NO_MODEL_BLOCK = [
    "- `tests/generation/test_utils.py::GenerationIntegrationTests"
    "::test_green_red_watermark_generation` [multi-gpu] (other, seen 7/7)",
]


def test_extract_targets_has_no_model_outside_tests_models():
    nodeids, model, _machine = verify.extract_verify_targets(
        NO_MODEL_BLOCK, "default-mt"
    )
    assert nodeids == [
        "tests/generation/test_utils.py::GenerationIntegrationTests"
        "::test_green_red_watermark_generation"
    ]
    assert model == ""


def test_verify_sends_a_placeholder_model_never_an_empty_string():
    # The clock jumps past the deadline so the poll gives up immediately; the
    # dispatch is already recorded and its inputs are all we assert on here.
    gh, clock = FakeGH(), Clock([0, 10**6])
    _run(gh, block_lines=NO_MODEL_BLOCK, monotonic=clock)
    (_o, _r, _wf, _ref, inputs) = gh.dispatched[0]
    assert inputs["model"] == verify._NO_MODEL
    assert inputs["model"]  # the point: `model` is required: true on the caller
    # No model folder means there is no collateral suite to run either.
    assert inputs["run_collateral"] == "false"


def test_reproduce_sends_a_placeholder_model_never_an_empty_string():
    # The clock jumps past the deadline so the poll gives up immediately; the
    # dispatch is already recorded and its inputs are all we assert on here.
    gh, clock = FakeGH(), Clock([0, 10**6])
    _run_repro(gh, block_lines=NO_MODEL_BLOCK, monotonic=clock)
    (_o, _r, _wf, _ref, inputs) = gh.dispatched[0]
    assert inputs["model"] == verify._NO_MODEL


def test_a_real_model_is_still_passed_through():
    # The clock jumps past the deadline so the poll gives up immediately; the
    # dispatch is already recorded and its inputs are all we assert on here.
    gh, clock = FakeGH(), Clock([0, 10**6])
    _run(gh, block_lines=BLOCK, run_collateral=True, monotonic=clock)
    (_o, _r, _wf, _ref, inputs) = gh.dispatched[0]
    assert inputs["model"] == "whisper"
    assert inputs["run_collateral"] == "true"


# ── patch_needs_collateral ───────────────────────────────────────────────────
# The gate re-runs the group's node-ids only, so a patch that edits scaffolding
# the whole class shares is unverified where it matters. transformers#48425 is
# the case: it changed the `input_audio` fixture, verified its 6 targeted tests
# green, and broke `test_to_rus_speech` in the same class.

_TARGETED = [
    "tests/models/seamless_m4t_v2/test_modeling_seamless_m4t_v2.py"
    "::SeamlessM4Tv2ModelIntegrationTest::test_speech_to_speech_model"
]


def _patch(path, *lines):
    head = (
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,6 +1,6 @@\n"
    )
    return head + "".join(f"{ln}\n" for ln in lines)


def test_a_shared_cached_property_fixture_asks_for_collateral():
    patch = _patch(
        "tests/models/seamless_m4t_v2/test_modeling_seamless_m4t_v2.py",
        "     @cached_property",
        "     def input_audio(self):",
        "         set_seed(42)",
        "-        return self.processor(audio=[features.tolist()], **kw)",
        "+        return self.processor(audio=features.tolist(), **kw)",
    )
    assert verify.patch_needs_collateral(patch, _TARGETED) is True


def test_a_teardown_asks_for_collateral():
    patch = _patch(
        "tests/models/glm4_moe/test_modeling_glm4_moe.py",
        "     def tearDown(self):",
        "-        cleanup(torch_device, gc_collect=False)",
        "+        cleanup(torch_device, gc_collect=True)",
    )
    assert verify.patch_needs_collateral(patch, _TARGETED) is True


def test_a_sibling_test_asks_for_collateral():
    patch = _patch(
        "tests/models/x/test_modeling_x.py",
        "     def test_some_other_thing(self):",
        "-        self.assertEqual(a, 1)",
        "+        self.assertEqual(a, 2)",
    )
    assert verify.patch_needs_collateral(patch, _TARGETED) is True


def test_a_change_inside_the_targeted_test_does_not():
    patch = _patch(
        "tests/models/seamless_m4t_v2/test_modeling_seamless_m4t_v2.py",
        "     def test_speech_to_speech_model(self):",
        "         out = model.generate(**inputs)",
        '-        self.assertEqual(text, "a")',
        '+        self.assertEqual(text, "b")',
    )
    assert verify.patch_needs_collateral(patch, _TARGETED) is False


def test_an_expectation_hunk_with_no_def_in_context_does_not():
    patch = _patch(
        "tests/models/seamless_m4t_v2/test_modeling_seamless_m4t_v2.py",
        "         out = model.generate(**inputs)",
        '-        self.assertEqual(text, "a")',
        '+        self.assertEqual(text, "b")',
        "         self.assertTrue(ok)",
    )
    assert verify.patch_needs_collateral(patch, _TARGETED) is False


def test_a_source_only_patch_does_not():
    patch = _patch(
        "src/transformers/models/x/modeling_x.py",
        "     def forward(self, x):",
        "-        return x",
        "+        return x + 1",
    )
    assert verify.patch_needs_collateral(patch, _TARGETED) is False


def test_a_source_change_next_to_a_test_change_still_counts():
    """A patch touching both is judged on its test half."""
    patch = _patch(
        "src/transformers/models/x/modeling_x.py",
        "-        return x",
        "+        return x + 1",
    ) + _patch(
        "tests/models/x/test_modeling_x.py",
        "     def setUp(self):",
        "-        self.model_id = 'a'",
        "+        self.model_id = 'b'",
    )
    assert verify.patch_needs_collateral(patch, _TARGETED) is True


def test_no_node_ids_treats_every_def_as_unwatched():
    patch = _patch(
        "tests/models/x/test_modeling_x.py",
        "     def test_thing(self):",
        "-        self.assertEqual(a, 1)",
        "+        self.assertEqual(a, 2)",
    )
    assert verify.patch_needs_collateral(patch, []) is True


def test_the_gate_passes_the_computed_collateral_flag_not_the_config_one():
    """A guard against re-pinning the gate to `cfg.verify_run_collateral`, which
    is off in prod: the whole point is that a scaffolding patch turns it on."""
    import inspect

    from reviewbot import tasks

    src = inspect.getsource(tasks._make_verify_gate)
    assert "patch_needs_collateral(" in src
    assert "run_collateral=collateral" in src
    assert "run_collateral=cfg.verify_run_collateral" not in src


def test_verdict_summary_is_emitted_with_the_per_test_outcomes():
    """The gate's node-id-by-node-id result reaches the job history.

    Until this event existed the artifact was read, used to decide the verdict,
    and then dropped — so a task page could say "GPU verify: fixed ✓" and had no
    way to say which tests that covered or what they did before the patch. The
    run URL answers it for a fortnight; the job row has to answer it for ever.
    """
    events = []
    gh = FakeGH(
        runs=[
            {
                "id": 5,
                "name": "serge verify whisper [corr-123]",
                "status": "completed",
                "html_url": "u",
            }
        ],
        artifacts=[{"id": 9, "name": "serge-verify-result-aws-g5-12xlarge-cache"}],
        zip_bytes=_zip_with(
            {
                "mode": "verify",
                "verdict": "fixed",
                "runs": 5,
                "machine_type": "aws-g5-12xlarge-cache",
                "targeted": [
                    {
                        "nodeid": "tests/a.py::t",
                        "baseline": "failed",
                        "patched": "green",
                    }
                ],
                "collateral_new_failures": [],
                # Big, already in the prompt, and not worth keeping for ever.
                "tracebacks": {"tests/a.py::t": "E   AssertionError\n" * 500},
            }
        ),
    )
    out = _run(gh, emit=lambda kind, text: events.append((kind, text)))

    assert out.is_fixed
    (kind, text) = next(e for e in events if e[0] == "verify_result")
    payload = json.loads(text)
    assert payload["verdict"] == "fixed"
    assert payload["runs"] == 5
    assert payload["run_url"] == "u"
    assert payload["targeted"] == [
        {"nodeid": "tests/a.py::t", "baseline": "failed", "patched": "green"}
    ]
    assert "tracebacks" not in payload


def test_verdict_summary_not_emitted_when_no_artifact_came_back():
    """A gate that never adjudicated must publish no per-test table.

    An empty `targeted` list rendered as a table reads as "no tests ran and that
    was fine", which is the opposite of what no_result means.
    """
    events = []
    gh = FakeGH(
        runs=[
            {"id": 5, "name": "serge verify whisper [corr-123]", "status": "completed"}
        ],
        artifacts=[],
        zip_bytes=b"",
    )
    out = _run(
        gh,
        emit=lambda kind, text: events.append((kind, text)),
        monotonic=Clock([0, 0, 0, 10_000]),
    )
    assert out.verdict == verify.NO_RESULT
    assert not [e for e in events if e[0] == "verify_result"]


# ── the verify gate targets the WHOLE candidate group ─────────────────────────
# The failure group below has two bullets. The gate must verify both, not just
# the single bullet most similar to the patch — a shared fix (e.g. a per-GPU
# `max_memory` cap on an IntegrationTest class) fixes every test in the group,
# so proving only one on GPU leaves the rest riding on the fix unverified. This
# is the "2 OOM tests flagged, 1 verified" gap (transformers#50483).

_GROUP_CTX = (
    "## Serge candidate failure group 1/1: cohere2_vision · OOM\n"
    "\n"
    "Failing tests:\n"
    "- `tests/models/cohere2_vision/test_modeling_cohere2_vision.py"
    "::Cohere2IntegrationTest::test_model_integration_forward` [multi-gpu] (OOM)\n"
    "- `tests/models/cohere2_vision/test_modeling_cohere2_vision.py"
    "::Cohere2IntegrationTest::test_model_integration_batched_generate` [multi-gpu] (OOM)\n"
    "  ```\n"
    "  torch.OutOfMemoryError: CUDA out of memory.\n"
    "  ```\n"
)


def test_gate_verifies_every_node_id_in_the_group_not_just_one_bullet():
    import types

    from reviewbot import tasks

    captured = {}

    def _fake_run_gpu_verify(gh, **kw):
        captured["block_lines"] = kw["block_lines"]
        return verify.VerifyOutcome(verdict=verify.FIXED, run_url="u")

    orig = tasks.run_gpu_verify
    tasks.run_gpu_verify = _fake_run_gpu_verify
    try:
        cfg = types.SimpleNamespace(
            verify_on_gpu=True,
            verify_machine_type="aws-g5-12xlarge-cache",
            verify_run_collateral=False,
            verify_workflow_file="verify.yml",
            verify_ref="main",
            verify_transformersci_ref="main",
            verify_poll_timeout=60,
            verify_poll_interval=5,
        )
        req = types.SimpleNamespace(
            context=_GROUP_CTX,
            owner="huggingface",
            repo="transformers",
            gpu_verify=True,
        )
        # The patch echoes only the second test's name — scoring would pick that
        # single bullet; the gate must still target both.
        plan = tasks.TaskPlan(
            title="Cap max_memory",
            body="",
            patch="test_model_integration_batched_generate",
        )
        gate = tasks._make_verify_gate(cfg, object(), req, plan, "job-1", lambda *a: None)
        assert gate is not None
        gate("base", "cand")
    finally:
        tasks.run_gpu_verify = orig

    node_ids = verify.extract_verify_targets(captured["block_lines"], "default")[0]
    assert any("test_model_integration_forward" in n for n in node_ids)
    assert any("test_model_integration_batched_generate" in n for n in node_ids)


def test_summary_preserves_only_well_formed_failure_changes():
    change = "OutOfMemoryError → AssertionError"
    row = {"nodeid": "x.py::t", "baseline": "failed", "patched": "failed"}
    entries = [
        {**row, "failure_changed": value}
        for value in (
            change,
            None,
            [],
            "ValueError → @invalid",
            change + "\nextra",
            "TypeError → TypeError",
        )
    ]
    outcome = verify.VerifyOutcome(verdict="not_fixed", result={"targeted": entries})
    tests = verify.verdict_summary(outcome)["targeted"]
    assert tests[0] == entries[0]
    assert tests[1:] == [row] * 5
