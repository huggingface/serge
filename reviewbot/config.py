import logging
import os
import shlex
import stat
import tempfile
from dataclasses import dataclass, field
from typing import Optional

from . import sandbox
from .sandbox import normalize_mode as normalize_sandbox_mode


log = logging.getLogger(__name__)


def _int_env(name: str, default: int) -> int:
    """Like int(os.environ[name]) with a default, but also treats an empty
    string as "use default" so unset GitHub Action secrets (which forward as
    "") don't blow up int parsing."""
    raw = (os.environ.get(name) or "").strip()
    return int(raw) if raw else default


def _load_private_key() -> Optional[str]:
    inline = os.environ.get("GITHUB_PRIVATE_KEY")
    if inline:
        return inline.replace("\\n", "\n")
    path = os.environ.get("GITHUB_PRIVATE_KEY_PATH")
    if not path:
        return None
    try:
        mode = os.stat(path).st_mode
        if stat.S_IMODE(mode) & 0o077:
            log.warning(
                "GITHUB_PRIVATE_KEY_PATH %s is group/world-readable "
                "(mode=%o); tighten permissions with `chmod 600 %s`",
                path,
                stat.S_IMODE(mode),
                path,
            )
    except OSError:
        pass
    with open(path, "r") as f:
        return f.read()


def _bool_env(name: str, default: bool = False) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Comma-separated values, or ``default`` when unset or empty."""
    values = tuple(
        v.strip() for v in (os.environ.get(name) or "").split(",") if v.strip()
    )
    return values or default


# The dataclass default and the ``from_env`` fallback are the SAME name on
# purpose. They were two literals until 2026-09-16, when lowering the repeat cap
# changed only the dataclass one — every production path builds its Config
# through ``from_env``, so the change shipped, deployed and did nothing, and the
# test asserted the field default so it passed. A constant makes the drift
# unrepresentable.
DEFAULT_TOOL_REPEAT_LIMIT = 3


@dataclass
class Config:
    # Only used in webhook mode (GitHub App). In Action mode the runner
    # provides GITHUB_TOKEN directly so these may be absent.
    github_app_id: Optional[str]
    github_private_key: Optional[str]
    github_webhook_secret: Optional[str]

    llm_api_base: str
    llm_api_key: str
    llm_model: Optional[str]
    llm_bill_to: Optional[str]
    llm_max_tokens: int
    llm_stream: bool

    mention_trigger: str
    review_event: str
    max_diff_chars: int
    review_rules_path: str
    helper_tools_path: str
    default_review_rules: str
    allow_approve: bool
    persona_header: str
    context_script_path: str
    context_script_timeout: int
    # Path to the checked-out PR head; when set, the LLM gets read-only
    # browse tools (read_file/list_dir/grep) rooted here. Empty disables
    # tool use entirely.
    repo_checkout_path: str
    tool_max_iterations: int
    # When true, tool_max_iterations caps total tool calls instead of only
    # blind tool turns. Used by /tasks to preserve final-answer budget.
    tool_max_iterations_strict: bool = False
    # X-HF-Session-id sent on every HF Router call of one job, for cost lookup.
    llm_billing_session_id: Optional[str] = None
    # Hard cap on cumulative *input* tokens consumed by LLM calls during a
    # single review (across all chunks and tool turns). When exceeded we
    # stop the agentic loop, ask the model for a final review with tools
    # off, and skip any remaining diff chunks. Set to 0 to disable.
    llm_max_input_tokens: int = 2_000_000
    # How many of the newest browse-tool results to keep verbatim in the
    # transcript sent each turn; older ones travel as a stub the model can
    # re-run (:mod:`reviewbot.transcript`). 0 — the default — sends the whole
    # transcript, which is what every run measured to date did. Non-zero is a
    # spend lever, not a quality one: the cap above counts each turn's entire
    # prompt, and on prod task d9d4b022 86% of a 2M-token session was the
    # transcript being re-sent. Read that module before setting it.
    tool_result_window: int = 0
    # How many *repeated* (byte-identical) tool calls to tolerate before
    # declaring the agent stuck and forcing a final answer. Each repeat is told
    # it is repeating; past this many the loop stops rather than spending the
    # rest of the input-token budget re-running the same search. 0 disables.
    #
    # 6 -> 3 on 2026-09-16, because the grace between the nudge and the cut-off
    # was never once used. Across the 25 sessions in the prod job store that
    # recorded a stop reason, `repeats` is only ever 0, 1, 2 or 6 — never 3, 4
    # or 5. The nudge fires at 3, and no session has ever recovered after it: a
    # session either repeats twice and moves on, or runs straight to the cap.
    # So the three turns after the first nudge are pure waste, and lowering the
    # cap cannot affect a session that behaves, because those never reach 3.
    tool_repeat_limit: int = DEFAULT_TOOL_REPEAT_LIMIT
    # The same problem measured a second way. The counter above keys on the
    # exact arguments, so re-reading one file at a different line range each
    # time is invisible to it — and that is the shape that dominates (prod task
    # 9d210794: 137 of 153 calls re-opened an already-opened path). Past this
    # many visits to one path, every further visit is told what it already has.
    # Higher than tool_repeat_limit on purpose: re-opening a file at a genuinely
    # new range is normal investigation. 0 disables the nudge.
    tool_path_revisit_limit: int = 3
    # Total re-opens across all paths before the loop is cut off and the budget
    # spent on an answer. Set well above any healthy session (the worst measured
    # spent 137 calls this way; the one that produced a PR about 10). 0 keeps
    # the nudges but never cuts the loop off.
    tool_path_trip_after: int = 40
    # Commit only the files the patch is responsible for, dropping files the
    # normalizer regenerated because the *base* was stale (see commit_scope).
    # Validation still runs repo-wide; this only bounds the commit.
    task_scope_commit_to_patch: bool = True
    # Globs always committed even when unrelated to the patch — the escape hatch
    # for a normalizer that rewrites cross-cutting generated files (e.g.
    # "src/transformers/utils/dummy_*.py").
    task_commit_always_include: list[str] = field(default_factory=list)

    # When true, published reviews carry a note that they came from a
    # non-production (staging) deployment. Set via the STAGING env var.
    is_staging: bool = False

    # Isolation policy for subprocesses that touch the PR tree (helper
    # tools, the .ai/context-script). One of "require" | "auto" | "off";
    # see reviewbot/sandbox.py and docs/security-architecture.md.
    # Production sets "require"; defaults to "auto" so unit tests and
    # local dev (no bubblewrap) run unsandboxed.
    helper_sandbox: str = sandbox.AUTO

    # Web-mode (reviewbot-web) settings. All optional in webhook/Action
    # modes; required only when require_web=True.
    github_oauth_client_id: Optional[str] = None
    github_oauth_client_secret: Optional[str] = None
    github_oauth_callback_url: Optional[str] = None
    web_session_secret: Optional[str] = None
    # Comma-separated lists. Either may be empty when DEV_NO_AUTH is on.
    web_allowed_users: tuple[str, ...] = ()
    web_allowed_orgs: tuple[str, ...] = ()
    # Admins (comma-separated GitHub logins) may view any user's review,
    # not just their own. Used to follow a shared review link that was
    # submitted by someone else via the web UI.
    web_admin_users: tuple[str, ...] = ()
    # SQLite file used by the web app to persist job metadata, drafts,
    # and structural event history. Default is relative to CWD so dev
    # works out of the box; deploy sets an absolute path.
    web_store_path: str = "jobs.db"
    # Global cap on persisted jobs. Older finished jobs are pruned;
    # running jobs are never pruned.
    web_job_retention: int = 25
    web_dev_no_auth: bool = False
    # Shared bare-clone + per-job worktree cache (see clone_cache.py).
    # Default lives under the system temp dir so dev works out of the box;
    # deploy points this at a dedicated EBS volume (e.g.
    # /var/lib/reviewbot/clones). TTL is how long an untouched bare repo
    # survives GC; depth is the shallow-fetch depth of the PR head.
    web_clone_cache_dir: str = ""
    web_clone_cache_ttl_seconds: int = 7 * 24 * 3600
    web_clone_depth: int = 50
    # Drop the Secure flag from the session cookie so plain-HTTP works
    # (typical for VPN-private deployments without TLS termination).
    # Independent of DEV_NO_AUTH: you can have mandatory auth without
    # HTTPS as long as the network path is trusted. Default off.
    web_insecure_cookies: bool = False
    # Optional ``reasoning_effort`` passed through on /v1/chat/completions.
    # Supported by some endpoints (OpenAI o-series, HF Router for the
    # Kimi-K2 thinking variants, etc.). Common values: "low", "medium",
    # "high". Leave empty to omit the parameter entirely.
    llm_reasoning_effort: Optional[str] = None
    # Public URL to install/configure the GitHub App that backs this
    # deployment. Defaults to the Hugging Face Serge App; override
    # per-deploy via WEB_GITHUB_APP_URL. (No longer surfaced in the UI
    # since the in-app help page was replaced by a link to the docs
    # site; retained for deployment config compatibility.)
    web_github_app_url: Optional[str] = "https://github.com/apps/sergereview"

    # --- Tasks flow (POST /tasks) -------------------------------------
    # serge's write-capable endpoint: a GitHub Actions job posts an
    # instruction + context (e.g. a failing-test report) and serge opens a
    # PR with a fix. Off by default — it requires the App to hold
    # Contents:write + Pull Requests:write and is a privilege escalation
    # over the read-only reviewer. Auth is GitHub Actions OIDC verified
    # against ``task_oidc_issuer``'s JWKS, authorized on the token's
    # ``repository`` claim; ``task_oidc_audience`` is the ``aud`` serge
    # requires the caller to mint the token with.
    task_api_enabled: bool = False
    task_oidc_issuer: str = "https://token.actions.githubusercontent.com"
    task_oidc_audience: str = "serge"
    # Let maintainers steer a serge-opened fix PR by commenting on it: a
    # ``mention_trigger`` comment on a PR whose head is in serge's own branch
    # namespace runs the write-capable task flow in ``existing_pr`` mode (revise
    # the patch), instead of a read-only review. Same author gate as a review
    # (MEMBER/OWNER/COLLABORATOR) plus the repo's ``task_write_enabled`` opt-in,
    # and the ``task_max_followups`` cap bounds the back-and-forth. Only serge's
    # own branches are ever targeted (the existing_pr ownership guard); comments
    # on human PRs stay reviews. Needs ``task_api_enabled``; default on where
    # tasks are enabled, so a deployment can turn just this off.
    task_comment_revision: bool = True

    # --- Dashboard API (/dashboard/*) -----------------------------------
    # GitHub writes the transformers-ci dashboard asks serge to make with its
    # App (re-run failed tests: cancel a CI run, dispatch a rerun caller), so
    # the public-facing exporter never holds a write credential. Off unless
    # DASHBOARD_API_TOKEN is set; the exporter sends it as a bearer token and
    # names the acting user, whom serge checks for write access itself. Every
    # operation is allowlisted: these repositories, cancelling only runs of
    # these workflow paths, dispatching only these workflow files.
    dashboard_api_token: str = ""
    dashboard_interactive_tasks_enabled: bool = False
    dashboard_mic_progress_url: str = ""
    # The exporter's /project-health/agent-work: the nightly triage's Fix
    # failures entries, relayed by /dashboard/itf-work. Off when empty.
    dashboard_itf_work_url: str = ""
    dashboard_repositories: tuple[str, ...] = (
        "huggingface/transformers",
        "huggingface/transformers-mic",
    )
    dashboard_cancel_workflows: tuple[str, ...] = (
        ".github/workflows/pr-ci-caller.yml",
        ".github/workflows/self-comment-ci.yml",
    )
    dashboard_dispatch_workflows: tuple[str, ...] = (
        "rerun-failed-cpu.yml",
        "rerun-failed-gpu.yml",
        "cloud-baselines.yml",
    )
    # Completion-token budget for the cheap product-vs-test classifier
    # (reviewbot/classify.py). Reasoning models (Kimi) burn tokens on reasoning
    # before emitting the JSON verdict, so the old 300 default always truncated
    # to `unclear — unparseable`. Tunable via CLASSIFY_MAX_TOKENS.
    classify_max_tokens: int = 4096
    # When the reproduced traceback classifies as `environment_issue` (runner OOM,
    # a missing/incompatible dependency, a checkpoint gone from the Hub), bail
    # after that one cheap classifier call instead of investigating: no source
    # patch fixes those, so the investigation could only end `no_fix`. Set
    # CLASSIFY_BAIL_ON_ENVIRONMENT=0 to investigate them anyway (the old
    # behaviour) if the label ever starts misfiring.
    classify_bail_on_environment: bool = True
    # Char budget for the reproduce/verify block **as a whole** when serge seeds
    # the GPU failures into the fix prompt — NOT a per-traceback cap. The
    # formatters show up to 5 tracebacks and divide this budget across the ones
    # actually present (tasks._tb_budget), because what has to fit somewhere is
    # the block, not one traceback:
    #
    #   * as a per-traceback cap of 40000 it produced a 121,417-char block
    #     (job f50c5e85) against a 40,000-char context — the block was appended
    #     past MAX_CONTEXT_CHARS and head-truncation deleted it outright (#103);
    #   * dropping the same knob to 12000 kept the block (25,197 chars on job
    #     d2d9c129) but cut each traceback to its last 12,000 chars, which for a
    #     25,586-char longrepr is the --showlocals tensor dump and none of the
    #     assertion diff. That job returned no_fix saying so.
    #
    # Sized to fit prompts.CONTEXT_TAIL_RESERVE_CHARS, so a full block survives
    # context truncation. Tunable via REPRODUCE_BLOCK_CHARS (REPRODUCE_TB_CHARS
    # is still read as a legacy alias).
    reproduce_block_chars: int = 32000
    # Optional task-only completion-token cap. When unset, tasks use the
    # normal llm_max_tokens value.
    task_llm_max_tokens: Optional[int] = None
    # Optional task-only input-token/tool caps. When unset, tasks use the
    # normal review values.
    task_llm_max_input_tokens: Optional[int] = None
    task_tool_max_iterations: Optional[int] = None
    # Task-only transcript window. Tasks are where the cap actually binds --
    # 16 of the 86 jobs in the 30 days to 2026-09-08 ended on
    # `input_token_cap`, at 65 turns on average — so this can be rolled out to
    # tasks without touching reviews.
    task_tool_result_window: Optional[int] = None
    # Cap on serge-authored commits per fix branch (follow-up loop guard).
    task_max_followups: int = 5

    # --- Task execution backend (per-task-pod model) ------------------
    # How the write-capable /tasks flow executes each task
    # (SERGE_PERTASK_POD_PLAN.md):
    #   "inprocess" (default) — run the agent loop in a serge thread pool
    #       (the legacy path);
    #   "docker"    — launch a per-task runner container
    #       (``reviewbot-task-runner``) that runs the whole loop + normalize
    #       and streams results back over the HTTP callback;
    #   "kubernetes"— launch a per-task runner Job (Phase 3).
    # The flag keeps the pod-per-task rollout reversible.
    task_execution: str = "inprocess"
    # How PR reviews execute — same backends as ``task_execution``
    # (SERGE_ORCHESTRATOR_PODS_PLAN.md Phase 3). "inprocess" runs the review loop
    # in a serge thread (today's behaviour, no kube needed); "docker"/"kubernetes"
    # run it in a per-review pod that streams the draft back over the callback.
    # Defaults to "inprocess" so serge reviews without a cluster; podding is opt-in
    # and reversible.
    review_execution: str = "inprocess"
    # Runner image for the docker/kubernetes backends (reviewbot layered on
    # the repo toolchain — see docker/Dockerfile.task-runner).
    task_runner_image: Optional[str] = None
    # Runner image for review pods. Reviews don't run ``make fix-repo``, so this
    # can be a slimmer serge-base image; falls back to task_runner_image when unset.
    review_runner_image: Optional[str] = None
    # Toolchain auto-refresh (serge#126). When set, each task launch first looks
    # for ``<task_runner_image tag><suffix>`` in the registry — a moving tag the
    # scheduled ``toolchain.yml`` workflow points at a rebuild of the SAME serge
    # commit with the target repo's current pins, published only after it passes
    # the gate — and launches that, pinned by digest. Missing or unreachable =
    # ``task_runner_image`` as configured. Empty = off.
    task_runner_toolchain_suffix: str = ""
    # When a task finds the normalize gate broken on the pristine checkout, ask
    # GitHub to run the refresh workflow now instead of at its next hourly run.
    # Needs a token with ``actions: write`` on ``toolchain_refresh_repo``;
    # unset token = the hourly schedule alone.
    toolchain_refresh_token: Optional[str] = None
    toolchain_refresh_repo: str = "huggingface/serge"
    toolchain_refresh_workflow: str = "toolchain.yml"
    # Base URL the runner POSTs events + the terminal result back to
    # (``{base}/internal/tasks/{job_id}/events``). In k8s this is serge's
    # in-cluster Service URL; for docker-on-host it points at the serge host
    # (e.g. http://host.docker.internal:8000, or http://localhost:8000 with
    # ``--network host``).
    task_callback_base_url: Optional[str] = None
    # Wall-clock cap (seconds) on a single runner container/Job. In kubernetes
    # this is the Job's activeDeadlineSeconds, so it is a hard kill, not a
    # request: see :mod:`reviewbot.budget`.
    task_runner_timeout: int = 3600
    # How much of that budget is held back for the tail — the final no-tools
    # answer, applying the patch, the repo normalizer, and the commit+push that
    # first makes the work durable. The agent loop stops when less than this is
    # left (``reviewer.STOP_DEADLINE``) instead of being killed mid-normalize
    # with a finished patch in hand. 0 (the default) derives it as
    # ``task_normalize_timeout + budget.WINDDOWN_SECONDS``, which is what the
    # tail actually has to cover; set it explicitly only to buy extra slack.
    task_tail_reserve: int = 0
    # docker backend egress firewall: the network the runner attaches to (an
    # ``internal`` net in prod, or "host" for local e2e) and the allowlisting
    # forward proxy egress is routed through (see launcher.DockerLaunchOptions).
    task_runner_network: Optional[str] = None
    task_runner_proxy: Optional[str] = None
    # Hosts that bypass the egress proxy — in kubernetes this must include
    # serge's own callback host (the callback goes straight to the serge pod,
    # not through the allowlisting gateway). Comma-separated, as NO_PROXY.
    task_runner_no_proxy: Optional[str] = None
    task_runner_memory: Optional[str] = None

    # --- Post-LLM normalize hook --------------------------------------
    # After the LLM patch is applied to the worktree and before serge
    # commits, optionally run the target repo's own normalizer (e.g. ``make
    # style && make fix-repo``) in a sandbox and fold its edits into the same
    # commit, so the opened PR is already conformant to the repo's standards
    # (no red repo-consistency CI, no follow-up commit). Opt-in: when
    # ``task_normalize_command`` is unset, the hook is skipped entirely and
    # serge stays repo-agnostic.
    #
    # ``task_normalize_command`` is the argv to run (operator/repo config,
    # never request-supplied). ``task_normalize_image`` is the docker image
    # (the repo's toolchain baked in) used by the ``docker`` backend;
    # ``task_sandbox_backend`` selects bwrap | docker | kubernetes | auto. The
    # command always runs network-isolated.
    task_normalize_command: Optional[list[str]] = None
    task_normalize_image: Optional[str] = None
    task_normalize_timeout: int = 1800
    task_normalize_memory: Optional[str] = None
    # Cheap "is the gate even passable" probe, run on the PRISTINE checkout
    # before any LLM work (see ``tasks.check_task_preflight``). The normalize
    # gate installs the worktree with ``--no-deps`` because the task pod's
    # egress allowlist has no PyPI, so it cannot repair a dependency pin that
    # moved on the target repo's ``main`` past what the runner image holds:
    # every checker that imports the package then dies and no patch can pass.
    # Give this the same install plus the smallest thing that would break --
    # for transformers, ``uv pip install -e . --system --no-deps`` then
    # ``python -c "import transformers"`` -- and the whole class of image drift
    # costs seconds instead of a full agent loop per candidate. Unset = no
    # probe (serge stays repo-agnostic). Operator config, never
    # request-supplied.
    task_preflight_command: Optional[list[str]] = None
    task_preflight_timeout: int = 300

    # -- project history (relore) ------------------------------------------
    # Base URL of the relore daemon that indexes this org's issue/PR history.
    # Empty = the history tools are not offered at all. The client is installed
    # in the images; see reviewbot/relore_tool.py for why we shell out to it
    # rather than calling /api/v1 by hand.
    relore_api: Optional[str] = None
    # Which repositories that daemon actually indexes, OWNER/NAME, comma
    # separated. The history tools appear in the schema only for a PR or task on
    # one of these: relore indexes a handful of repos, and on an unindexed one
    # every call would come back empty while the model spent turns finding that
    # out. Config rather than discovery, so the tool schema is deterministic and
    # a deploy decides it.
    relore_repos: tuple[str, ...] = ()
    # Per-call wall clock for the client subprocess.
    relore_timeout: int = 45
    # How many times the LLM may be asked to correct its patch when the
    # normalizer rejects it (or the patch fails to apply). 0 disables the
    # feedback loop (validate once, accept whatever the model produced). The
    # model gets up to ``task_normalize_max_retries + 1`` patch attempts.
    task_normalize_max_retries: int = 2
    # Reject (and send back for correction) a patch whose test-expectation
    # change does not have the shape maintainers accept: only the CI runner's
    # Expectations key may change, no tolerance may loosen
    # (reviewbot/expectation_keys.py). Rides the same retry budget as the
    # normalizer; a violation that survives it is flagged in the PR body.
    task_expectation_key_check: bool = True
    # A *hard* violation (the value itself is wrong: drift, a changed count,
    # broken text, a loosened tolerance) that survives the budget opens no PR
    # and ends the task no_fix. Off: it opens with the warning, like a soft one.
    task_expectation_hard_block: bool = True
    # Label a new PR `auto-merge-candidate` when the dispatcher asked for it and
    # the patch is a runner-key value update within drift
    # (reviewbot/auto_merge.py). serge never merges: a separate sweeper does,
    # after a 7-day objection window. Off until that sweeper exists.
    task_auto_merge_label: bool = False
    # Decide the PR's "Verified on GPU" claim per test: a test whose expected
    # values the patch rewrote passes by construction, whatever else the patch
    # changed (reviewbot/expected_values.py). Off: decided for the whole patch.
    task_claim_per_test: bool = False
    # Optional free-text guidance injected into the task system prompt and the
    # normalize-failure feedback, alongside the normalize command. Use it to
    # encode policy the command itself can't express — e.g. "prefer root-cause
    # fixes over `# noqa`/`# type: ignore` suppressions", or repo-specific
    # conventions. Operator config, never request-supplied.
    task_normalize_guidance: Optional[str] = None
    # One extra LLM call that shortens verbose prose serge itself wrote (see
    # :mod:`reviewbot.brevity`). Two independent switches because they act on
    # different flows: ``task_comment_brevity`` shortens the comments a patch
    # adds, right before the normalizer runs over them;
    # ``review_comment_brevity`` shortens a review's summary and inline comment
    # bodies before they are stored as a draft. Both default on: the LENGTH
    # block in the task prompt did not stop Kimi writing four-line comments
    # over one-line assignments, and both passes fail open, so the worst case
    # is the un-condensed text we would have shipped anyway.
    task_comment_brevity: bool = True
    review_comment_brevity: bool = True
    # One small tool-enabled check per review finding before the draft is
    # stored; refuted findings are dropped (see :mod:`reviewbot.verify_findings`).
    # Off by default: it costs one short agent loop per finding.
    review_verify_findings: bool = False
    review_verify_max_findings: int = 25
    # Column to wrap a rewritten comment at. Under ruff's line-length in both
    # repos we target, so the pass cannot introduce a line-too-long the
    # normalizer would then have to fix.
    comment_brevity_width: int = 88
    # Comments shorter than this are left alone: a comment that already fits on
    # one line is not the verbosity this pass exists for, and asking about it
    # spends the model's attention for nothing.
    comment_brevity_min_chars: int = 100
    # Hard cap on how many comments/bodies one call is asked about (longest
    # first). Bounds the prompt for a pathological patch.
    comment_brevity_max_items: int = 40
    # §3.4 of the relore-in-ITF plan: one extra LLM call that asks whether the
    # finished patch contradicts what maintainers already decided about the
    # lines it changes (:mod:`reviewbot.guidance`). Advisory — it writes a PR
    # body section and gates nothing.
    #
    # Default OFF, unlike the brevity passes, and for a reason that is not
    # timidity: this one PUBLISHES a judgement about a named maintainer's
    # review on a public pull request, and its false-positive rate has never
    # been measured on real patches. Turn it on once
    # `serge/playbooks/guidance-check-replay.py` has been run over a batch and
    # the rate written down.
    task_guidance_check: bool = False
    # Changed lines asked about per patch, and per file within it. Each is a
    # relore call made while the task holds a runner.
    guidance_max_anchors: int = 8
    guidance_max_anchors_per_file: int = 3
    task_sandbox_backend: str = sandbox.AUTO_BACKEND
    # Kubernetes placement for the per-task runner Jobs (TASK_EXECUTION=
    # kubernetes; see SERGE_PERTASK_POD_PLAN.md). ``task_k8s_namespace`` defaults
    # to the in-cluster namespace at runtime; ``task_k8s_service_account`` is the
    # task *pods'* SA (they hold no API token regardless).
    task_k8s_namespace: Optional[str] = None
    task_k8s_service_account: Optional[str] = None
    # nodeSelector for the task Job pods, as "key=value,key2=value2"
    # (e.g. "scheduling.cast.ai/node-template=default-by-castai").
    task_k8s_node_selector: Optional[str] = None
    # Name of the serge-egress ConfigMap + Deployment (both share this name).
    # Set by helm to "<release>-egress". When set on the kubernetes backend,
    # serge keeps the proxy's allowlist in sync with the configured LLM
    # provider hosts (see webapp._sync_egress_allowlist). "" = never touch it.
    task_egress_name: Optional[str] = None
    # --- GPU verify loop (opt-in) ------------------------------------------
    # When enabled, a new_pr task runs its targeted @slow tests on GPU (via the
    # serge-verify-caller.yml workflow_dispatch in the target repo) after the
    # candidate branch/commit is created but BEFORE the PR is opened, and only
    # opens the PR when the verdict is `fixed`. Default off = unchanged behavior.
    # Requires the serge GitHub App to be granted `Actions: read and write`.
    verify_on_gpu: bool = False
    # Reproduce-first: before investigating, run the group's targeted tests on
    # GPU at the base commit to confirm the failure is real, then classify it
    # (product vs test issue) and seed the LLM with the real traceback. Bails the
    # group (no LLM, no PR) when it does not reproduce. Requires verify_on_gpu.
    # Fail-open: any GPU/infra error proceeds to investigate — the end verify
    # gate still guards the PR. See docs/plans/serge-reproduce-first.md.
    verify_reproduce_first: bool = False
    verify_workflow_file: str = "serge-verify-caller.yml"
    # Ref the caller workflow lives on (its file must exist here to dispatch).
    verify_ref: str = "main"
    # transformers-ci ref the workflow installs the verdict tool from.
    verify_transformersci_ref: str = "main"
    # Also run the full tests/models/<model> slow suite on both trees.
    verify_run_collateral: bool = False
    # Runner group used when the failure group carries no [single|multi-gpu] tag.
    verify_machine_type: str = "aws-g5-12xlarge-cache"
    verify_poll_timeout: int = 2400
    verify_poll_interval: int = 30
    # Extra LLM rounds after the first when GPU verify says the patch didn't fix
    # the tests: re-prompt with the fresh tracebacks. 0 = verify once, no retry.
    verify_max_rounds: int = 2
    # Optional Slack notification for PRs created by the /tasks flow.
    # Defaults to the org-level CI feedback Slack secrets; the transformers CI
    # names remain supported as fallbacks.
    slack_bot_token: Optional[str] = None
    slack_report_channel: Optional[str] = None

    @property
    def needs_isolated_checkout(self) -> bool:
        """Whether the /tasks checkout must be a self-contained git clone
        rather than a linked worktree.

        True only when an in-loop normalizer runs inside a container sandbox
        that binds *just* the worktree (``docker``, and ``auto`` which may
        resolve to docker), so in-sandbox git works. When normalize is
        unconfigured, or the dev-only ``bwrap`` backend is used, the cheaper
        linked worktree is kept (see :meth:`CloneCache.acquire_ref`)."""
        return bool(self.task_normalize_command) and self.task_sandbox_backend in (
            sandbox.DOCKER_BACKEND,
            sandbox.AUTO_BACKEND,
        )

    @classmethod
    def from_env(
        cls,
        *,
        require_app: bool = True,
        require_web: bool = False,
    ) -> "Config":
        app_id = os.environ.get("GITHUB_APP_ID")
        private_key = _load_private_key()
        webhook_secret = os.environ.get("GITHUB_WEBHOOK_SECRET")

        if require_app or require_web:
            # Web mode also publishes via the App, so it needs the App
            # credentials too — webhook secret is only required for the
            # inbound-events surface.
            required = [
                ("GITHUB_APP_ID", app_id),
                ("GITHUB_PRIVATE_KEY / GITHUB_PRIVATE_KEY_PATH", private_key),
            ]
            if require_app:
                required.append(("GITHUB_WEBHOOK_SECRET", webhook_secret))
            missing = [name for name, val in required if not val]
            if missing:
                mode = "webhook mode" if require_app else "web mode"
                raise RuntimeError(
                    f"Missing required env vars for {mode}: " + ", ".join(missing)
                )

        task_execution = (
            os.environ.get("TASK_EXECUTION") or "inprocess"
        ).strip().lower() or "inprocess"
        if task_execution not in ("inprocess", "docker", "kubernetes"):
            raise RuntimeError(
                "TASK_EXECUTION must be one of inprocess|docker|kubernetes, "
                f"got {task_execution!r}"
            )

        review_execution = (
            os.environ.get("REVIEW_EXECUTION") or "inprocess"
        ).strip().lower() or "inprocess"
        if review_execution not in ("inprocess", "docker", "kubernetes"):
            raise RuntimeError(
                "REVIEW_EXECUTION must be one of inprocess|docker|kubernetes, "
                f"got {review_execution!r}"
            )

        oauth_client_id = os.environ.get("GITHUB_OAUTH_CLIENT_ID") or None
        oauth_client_secret = os.environ.get("GITHUB_OAUTH_CLIENT_SECRET") or None
        oauth_callback_url = os.environ.get("GITHUB_OAUTH_CALLBACK_URL") or None
        session_secret = os.environ.get("WEB_SESSION_SECRET") or None
        dev_no_auth = _bool_env("DEV_NO_AUTH", False)
        allowed_users = tuple(
            u.strip().lower()
            for u in (os.environ.get("WEB_ALLOWED_USERS") or "").split(",")
            if u.strip()
        )
        allowed_orgs = tuple(
            o.strip().lower()
            for o in (os.environ.get("WEB_ALLOWED_ORG") or "").split(",")
            if o.strip()
        )
        admin_users = tuple(
            u.strip().lower()
            for u in (os.environ.get("WEB_ADMIN_USERS") or "").split(",")
            if u.strip()
        )

        if require_web and not dev_no_auth:
            missing_web = [
                name
                for name, val in [
                    ("GITHUB_OAUTH_CLIENT_ID", oauth_client_id),
                    ("GITHUB_OAUTH_CLIENT_SECRET", oauth_client_secret),
                    ("WEB_SESSION_SECRET", session_secret),
                ]
                if not val
            ]
            if missing_web:
                raise RuntimeError(
                    "Missing required env vars for web mode "
                    "(set DEV_NO_AUTH=1 to bypass for local testing): "
                    + ", ".join(missing_web)
                )
            if not allowed_users and not allowed_orgs:
                raise RuntimeError(
                    "Web mode requires WEB_ALLOWED_USERS and/or WEB_ALLOWED_ORG "
                    "(comma-separated). Set DEV_NO_AUTH=1 to bypass for local testing."
                )

        # In web mode, per-repo API keys live in the DB (provider_configs)
        # so LLM_API_KEY is no longer required at startup. Action /
        # webhook modes still need it because there's no per-request
        # operator picking a config.
        if require_web:
            llm_api_key = os.environ.get("LLM_API_KEY", "")
        else:
            llm_api_key = os.environ["LLM_API_KEY"]

        return cls(
            github_app_id=app_id,
            github_private_key=private_key,
            github_webhook_secret=webhook_secret,
            llm_api_base=(
                os.environ.get("LLM_BASE_URL")
                or os.environ.get("LLM_API_BASE")
                or "https://api.openai.com/v1"
            ).rstrip("/"),
            llm_api_key=llm_api_key,
            llm_model=os.environ.get("LLM_MODEL") or None,
            llm_bill_to=os.environ.get("LLM_BILL_TO") or None,
            llm_max_tokens=_int_env("LLM_MAX_TOKENS", 4096),
            classify_max_tokens=_int_env("CLASSIFY_MAX_TOKENS", 4096),
            classify_bail_on_environment=_bool_env(
                "CLASSIFY_BAIL_ON_ENVIRONMENT", True
            ),
            reproduce_block_chars=_int_env(
                "REPRODUCE_BLOCK_CHARS", _int_env("REPRODUCE_TB_CHARS", 32000)
            ),
            # Streaming on by default — the web UI's live token counter
            # and reasoning display rely on incremental SSE chunks. Set
            # LLM_STREAM=0 to fall back to the buffered REST path.
            llm_stream=_bool_env("LLM_STREAM", True),
            llm_reasoning_effort=(os.environ.get("LLM_REASONING_EFFORT") or "").strip()
            or None,
            mention_trigger=os.environ.get("MENTION_TRIGGER", "@askserge"),
            review_event=os.environ.get("REVIEW_EVENT", "COMMENT"),
            max_diff_chars=_int_env("MAX_DIFF_CHARS", 200000),
            review_rules_path=os.environ.get(
                "REVIEW_RULES_PATH", ".ai/review-rules.md"
            ),
            helper_tools_path=os.environ.get(
                "HELPER_TOOLS_PATH", ".ai/review-tools.json"
            ),
            default_review_rules=os.environ.get(
                "DEFAULT_REVIEW_RULES",
                "Apply general Python correctness and security standards.",
            ),
            allow_approve=_bool_env("ALLOW_APPROVE", False),
            persona_header=os.environ.get("PERSONA_HEADER", "🤗 **Serge** says:"),
            context_script_path=os.environ.get(
                "CONTEXT_SCRIPT_PATH", ".ai/context-script"
            ),
            context_script_timeout=_int_env("CONTEXT_SCRIPT_TIMEOUT", 30),
            repo_checkout_path=(os.environ.get("REPO_CHECKOUT_PATH") or "").strip(),
            helper_sandbox=normalize_sandbox_mode(os.environ.get("HELPER_SANDBOX")),
            # Set TOOL_MAX_ITERATIONS=0 to disable the cap entirely;
            # otherwise the agentic loop bails out after this many
            # blind tool-call turns and asks for a final answer with
            # tools off. The default is generous so that tool-heavy
            # investigations (browse + grep + helper linter) on large
            # PRs complete without being forced to truncate.
            tool_max_iterations=_int_env("TOOL_MAX_ITERATIONS", 30),
            llm_max_input_tokens=_int_env("LLM_MAX_INPUT_TOKENS", 2_000_000),
            tool_result_window=_int_env("TOOL_RESULT_WINDOW", 0),
            tool_repeat_limit=_int_env("TOOL_REPEAT_LIMIT", DEFAULT_TOOL_REPEAT_LIMIT),
            tool_path_revisit_limit=_int_env("TOOL_PATH_REVISIT_LIMIT", 3),
            tool_path_trip_after=_int_env("TOOL_PATH_TRIP_AFTER", 40),
            task_scope_commit_to_patch=_bool_env("TASK_SCOPE_COMMIT_TO_PATCH", True),
            task_commit_always_include=[
                p.strip()
                for p in (os.environ.get("TASK_COMMIT_ALWAYS_INCLUDE") or "").split(",")
                if p.strip()
            ],
            is_staging=_bool_env("STAGING", False),
            github_oauth_client_id=oauth_client_id,
            github_oauth_client_secret=oauth_client_secret,
            github_oauth_callback_url=oauth_callback_url,
            web_session_secret=session_secret,
            web_allowed_users=allowed_users,
            web_allowed_orgs=allowed_orgs,
            web_admin_users=admin_users,
            web_store_path=(os.environ.get("WEB_STORE_PATH") or "jobs.db").strip()
            or "jobs.db",
            web_job_retention=_int_env("WEB_JOB_RETENTION", 25),
            web_dev_no_auth=dev_no_auth,
            web_insecure_cookies=_bool_env("WEB_INSECURE_COOKIES", False),
            web_clone_cache_dir=(os.environ.get("WEB_CLONE_CACHE_DIR") or "").strip()
            or os.path.join(tempfile.gettempdir(), "reviewbot-clones"),
            web_clone_cache_ttl_seconds=_int_env(
                "WEB_CLONE_CACHE_TTL_SECONDS", 7 * 24 * 3600
            ),
            web_clone_depth=_int_env("WEB_CLONE_DEPTH", 50),
            web_github_app_url=(os.environ.get("WEB_GITHUB_APP_URL") or "").strip()
            or "https://github.com/apps/sergereview",
            task_api_enabled=_bool_env("TASK_API_ENABLED", False),
            task_comment_revision=_bool_env("TASK_COMMENT_REVISION", True),
            task_oidc_issuer=(os.environ.get("TASK_OIDC_ISSUER") or "").strip()
            or "https://token.actions.githubusercontent.com",
            task_oidc_audience=(os.environ.get("TASK_OIDC_AUDIENCE") or "").strip()
            or "serge",
            dashboard_api_token=(os.environ.get("DASHBOARD_API_TOKEN") or "").strip(),
            dashboard_interactive_tasks_enabled=os.environ.get(
                "DASHBOARD_INTERACTIVE_TASKS_ENABLED", ""
            )
            == "1",
            dashboard_repositories=_csv_env(
                "DASHBOARD_REPOSITORIES", Config.dashboard_repositories
            ),
            dashboard_mic_progress_url=(
                os.environ.get("DASHBOARD_MIC_PROGRESS_URL") or ""
            ).strip(),
            dashboard_itf_work_url=(
                os.environ.get("DASHBOARD_ITF_WORK_URL") or ""
            ).strip(),
            dashboard_cancel_workflows=_csv_env(
                "DASHBOARD_CANCEL_WORKFLOWS", Config.dashboard_cancel_workflows
            ),
            dashboard_dispatch_workflows=_csv_env(
                "DASHBOARD_DISPATCH_WORKFLOWS", Config.dashboard_dispatch_workflows
            ),
            task_llm_max_tokens=(_int_env("TASK_LLM_MAX_TOKENS", 0) or None),
            task_llm_max_input_tokens=(
                _int_env("TASK_LLM_MAX_INPUT_TOKENS", 0) or None
            ),
            task_tool_max_iterations=(_int_env("TASK_TOOL_MAX_ITERATIONS", 0) or None),
            task_tool_result_window=(_int_env("TASK_TOOL_RESULT_WINDOW", 0) or None),
            task_max_followups=_int_env("TASK_MAX_FOLLOWUPS", 5),
            task_execution=task_execution,
            review_execution=review_execution,
            task_runner_image=(os.environ.get("TASK_RUNNER_IMAGE") or "").strip()
            or None,
            review_runner_image=(os.environ.get("REVIEW_RUNNER_IMAGE") or "").strip()
            or None,
            task_runner_toolchain_suffix=(
                os.environ.get("TASK_RUNNER_TOOLCHAIN_SUFFIX") or ""
            ).strip(),
            toolchain_refresh_token=(
                os.environ.get("TOOLCHAIN_REFRESH_TOKEN") or ""
            ).strip()
            or None,
            toolchain_refresh_repo=(
                os.environ.get("TOOLCHAIN_REFRESH_REPO") or "huggingface/serge"
            ).strip(),
            toolchain_refresh_workflow=(
                os.environ.get("TOOLCHAIN_REFRESH_WORKFLOW") or "toolchain.yml"
            ).strip(),
            task_callback_base_url=(os.environ.get("TASK_CALLBACK_BASE_URL") or "")
            .strip()
            .rstrip("/")
            or None,
            task_runner_timeout=_int_env("TASK_RUNNER_TIMEOUT", 3600),
            task_tail_reserve=_int_env("TASK_TAIL_RESERVE", 0),
            task_runner_network=(os.environ.get("TASK_RUNNER_NETWORK") or "").strip()
            or None,
            task_runner_proxy=(os.environ.get("TASK_RUNNER_PROXY") or "").strip()
            or None,
            task_runner_no_proxy=(os.environ.get("TASK_RUNNER_NO_PROXY") or "").strip()
            or None,
            task_runner_memory=(os.environ.get("TASK_RUNNER_MEMORY") or "").strip()
            or None,
            task_normalize_command=(
                shlex.split(os.environ.get("TASK_NORMALIZE_COMMAND") or "") or None
            ),
            task_normalize_image=(os.environ.get("TASK_NORMALIZE_IMAGE") or "").strip()
            or None,
            task_normalize_timeout=_int_env("TASK_NORMALIZE_TIMEOUT", 1800),
            task_normalize_memory=(
                os.environ.get("TASK_NORMALIZE_MEMORY") or ""
            ).strip()
            or None,
            task_normalize_max_retries=_int_env("TASK_NORMALIZE_MAX_RETRIES", 2),
            task_expectation_key_check=_bool_env("TASK_EXPECTATION_KEY_CHECK", True),
            task_expectation_hard_block=_bool_env("TASK_EXPECTATION_HARD_BLOCK", True),
            task_auto_merge_label=_bool_env("TASK_AUTO_MERGE_LABEL", False),
            task_claim_per_test=_bool_env("TASK_CLAIM_PER_TEST", False),
            task_preflight_command=(
                shlex.split(os.environ.get("TASK_PREFLIGHT_COMMAND") or "") or None
            ),
            task_preflight_timeout=_int_env("TASK_PREFLIGHT_TIMEOUT", 300),
            relore_api=(os.environ.get("RELORE_API") or "").strip() or None,
            relore_repos=tuple(
                name.strip()
                for name in (os.environ.get("RELORE_REPOS") or "").split(",")
                if name.strip()
            ),
            relore_timeout=_int_env("RELORE_TIMEOUT", 45),
            task_normalize_guidance=(
                os.environ.get("TASK_NORMALIZE_GUIDANCE") or ""
            ).strip()
            or None,
            task_comment_brevity=_bool_env("TASK_COMMENT_BREVITY", True),
            review_comment_brevity=_bool_env("REVIEW_COMMENT_BREVITY", True),
            review_verify_findings=_bool_env("REVIEW_VERIFY_FINDINGS", False),
            review_verify_max_findings=_int_env("REVIEW_VERIFY_MAX_FINDINGS", 25),
            comment_brevity_width=_int_env("COMMENT_BREVITY_WIDTH", 88),
            comment_brevity_min_chars=_int_env("COMMENT_BREVITY_MIN_CHARS", 100),
            comment_brevity_max_items=_int_env("COMMENT_BREVITY_MAX_ITEMS", 40),
            task_guidance_check=_bool_env("TASK_GUIDANCE_CHECK", False),
            guidance_max_anchors=_int_env("GUIDANCE_MAX_ANCHORS", 8),
            guidance_max_anchors_per_file=_int_env("GUIDANCE_MAX_ANCHORS_PER_FILE", 3),
            task_sandbox_backend=sandbox.normalize_backend(
                os.environ.get("TASK_SANDBOX_BACKEND")
            ),
            task_k8s_namespace=(os.environ.get("TASK_K8S_NAMESPACE") or "").strip()
            or None,
            task_k8s_service_account=(
                os.environ.get("TASK_K8S_SERVICE_ACCOUNT") or ""
            ).strip()
            or None,
            task_k8s_node_selector=(
                os.environ.get("TASK_K8S_NODE_SELECTOR") or ""
            ).strip()
            or None,
            task_egress_name=(os.environ.get("TASK_EGRESS_NAME") or "").strip() or None,
            verify_on_gpu=_bool_env("VERIFY_ON_GPU", False),
            verify_reproduce_first=_bool_env("VERIFY_REPRODUCE_FIRST", False),
            verify_workflow_file=(
                os.environ.get("VERIFY_WORKFLOW_FILE") or "serge-verify-caller.yml"
            ).strip(),
            verify_ref=(os.environ.get("VERIFY_REF") or "main").strip(),
            verify_transformersci_ref=(
                os.environ.get("VERIFY_TRANSFORMERSCI_REF") or "main"
            ).strip(),
            verify_run_collateral=_bool_env("VERIFY_RUN_COLLATERAL", False),
            verify_machine_type=(
                os.environ.get("VERIFY_MACHINE_TYPE") or "aws-g5-12xlarge-cache"
            ).strip(),
            verify_poll_timeout=_int_env("VERIFY_POLL_TIMEOUT", 2400),
            verify_poll_interval=_int_env("VERIFY_POLL_INTERVAL", 30),
            verify_max_rounds=_int_env("VERIFY_MAX_ROUNDS", 2),
            slack_bot_token=(
                os.environ.get("SLACK_CIFEEDBACK_BOT_TOKEN")
                or os.environ.get("CI_SLACK_BOT_TOKEN")
                or ""
            ).strip()
            or None,
            slack_report_channel=(
                os.environ.get("SLACK_CIFEEDBACK_CHANNEL")
                or os.environ.get("SLACK_REPORT_CHANNEL")
                or ""
            ).strip()
            or None,
        )
