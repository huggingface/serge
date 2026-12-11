"""Interactive web mode: a small FastAPI app that lets a logged-in user
trigger a Serge review on a PR, watch it stream live, then tweak the
summary + per-comment text (or discard individual inline comments)
before publishing. The published review still goes out under the
GitHub App identity — OAuth is only used for access control.
"""

import asyncio
import json
import dataclasses
import hashlib
import html as _html
import hmac
import json as _json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx
import requests
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from itsdangerous import BadSignature, URLSafeSerializer

from . import (
    __version__,
    build_info,
    dashboard_api,
    git_sha,
    task_pr_close,
    itf_work,
    mic_progress,
)
from .billing import fetch_session_cost
from .clone_cache import CloneCache, Checkout
from .config import Config
from .github_auth import (
    AppNotInstalledError,
    installation_id_for_repo,
    installation_token,
    installation_token_for_repo,
    user_is_org_member,
)
from .github_client import GitHubClient
from .k8s_sandbox import (
    K8sSandboxError,
    cleanup_task_job,
    collect_task_result,
    list_task_pods,
    parse_node_selector,
    poll_task_job,
    sync_egress_allowlist,
)
from .launcher import (
    DockerLaunchOptions,
    K8sLaunchOptions,
    build_spec,
    create_kubernetes,
    launch_docker,
    runner_config,
)
from .errors import format_github_http_error as _format_github_http_error
from .errors import format_llm_error as _format_llm_error
from .llm_client import ChatCompletionClient, LLMResponseError
from .oidc import OIDCError, verify_token
from .reviewer import (
    DraftComment,
    EmptyReviewError,
    ReviewDraft,
    ReviewEdits,
    ReviewRequest,
    _UnparseableLLMOutput,
    merge_session_records,
    no_llm_session_record,
    STOP_NO_LLM_TURNS,
    STOP_RUNNER_LOST,
    prepare_review,
    publish_review,
    run_followup,
)
from .metrics import render_job_metrics
from .slack_tool import post_task_finished_notification
from .store import JobStore, decode_draft
from .task_report import build_steps, build_tool_usage, split_instruction
from .tasks import (
    SERGE_BRANCH_NAMESPACE,
    TaskError,
    TaskResult,
    TaskRequest,
    build_task_request,
    check_task_preflight,
    format_pr_files_diff,
    prepare_and_publish_candidate,
    resolve_existing_pr,
    task_candidate_requests,
)
from .toolchain_refresh import RefreshDispatcher, is_gate_broken, resolve_runner_image
from .triggers import build_review_request, strip_trigger_mention

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("serge.web")

cfg = Config.from_env(require_app=False, require_web=True)
_toolchain_dispatcher = RefreshDispatcher(
    token=cfg.toolchain_refresh_token,
    repo=cfg.toolchain_refresh_repo,
    workflow=cfg.toolchain_refresh_workflow,
    serge_ref=git_sha() or "",
)
log.info(
    "Config: llm_stream=%s, llm_max_tokens=%d, tool_max_iterations=%s, "
    "llm_max_input_tokens=%s, tool_result_window=%s, max_diff_chars=%d, "
    "mention_trigger=%r",
    cfg.llm_stream,
    cfg.llm_max_tokens,
    cfg.tool_max_iterations if cfg.tool_max_iterations > 0 else "unlimited",
    cfg.llm_max_input_tokens if cfg.llm_max_input_tokens > 0 else "unlimited",
    cfg.tool_result_window if cfg.tool_result_window > 0 else "off",
    cfg.max_diff_chars,
    cfg.mention_trigger,
)

_SESSION_COOKIE = "serge_session"
_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

# GitHub limits owner / repo names to ASCII alphanumerics plus a few
# punctuation chars; we enforce the same so URL-pattern attacks (`..`,
# encoded slashes, empty strings) can't leak through into API calls.
_GH_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_TRIGGER_COMMENT_CHARS = 4000
# A dispatched task's instruction is not a comment somebody typed: the nightly
# sends a generated brief of a fixed trunk plus a per-category addendum, and the
# real ones run to ~7,200 characters. Storing them under the comment cap cut
# every one of them off mid-sentence and — because the task page renders this
# field — showed the operator 55% of what the model was actually told, with
# nothing saying so. The instruction the model receives was never affected; only
# the record of it was. The cap stays (this is a row in the job store, not a
# blob) but it is now clear of a real brief, and truncation announces itself.
_MAX_TASK_INSTRUCTION_CHARS = 20000
_TRUNCATION_NOTE = "\n\n… [instruction truncated at {cap:,} chars for display]"


def _stored_instruction(instruction: str) -> str:
    """The task instruction as the job row keeps it, truncation made visible."""
    if len(instruction) <= _MAX_TASK_INSTRUCTION_CHARS:
        return instruction
    return instruction[:_MAX_TASK_INSTRUCTION_CHARS] + _TRUNCATION_NOTE.format(
        cap=_MAX_TASK_INSTRUCTION_CHARS
    )


_LLM_PROVIDER_HF = "hf"
_LLM_PROVIDER_OPENAI = "openai"
_LLM_PROVIDER_ANTHROPIC = "anthropic"
_LLM_PROVIDER_CUSTOM = "custom"
_LLM_PROVIDER_BASES = {
    _LLM_PROVIDER_HF: "https://router.huggingface.co/v1",
    _LLM_PROVIDER_OPENAI: "https://api.openai.com/v1",
    _LLM_PROVIDER_ANTHROPIC: "https://api.anthropic.com",
}
_LLM_PROVIDER_DEFAULT_MODELS = {
    _LLM_PROVIDER_ANTHROPIC: "claude-opus-4-6",
}

# HF Inference Providers catalogue. The public router /v1/models endpoint
# lists every model the HF Router can serve along with per-provider tool
# support; we surface the tool-capable subset as a dropdown on the submit /
# admin forms so users don't have to hand-type model ids. Cached in-process
# (the list is large and changes slowly) and refreshed lazily on expiry.
_HF_MODELS_URL = f"{_LLM_PROVIDER_BASES[_LLM_PROVIDER_HF]}/models"
_HF_MODELS_TTL_SECONDS = 15 * 60
_hf_models_lock = threading.Lock()
_hf_models_cache: dict[str, Any] = {"fetched_at": 0.0, "models": []}


# ---------------------------------------------------------------------------
# Session handling: signed cookies via itsdangerous (no DB).
# ---------------------------------------------------------------------------
def _resolve_session_secret() -> str:
    secret = (cfg.web_session_secret or "").strip()
    if secret:
        return secret
    if not cfg.web_dev_no_auth:
        # Config.from_env(require_web=True) already enforces this when
        # DEV_NO_AUTH is off; the assert is a belt-and-braces guard so we
        # never silently fall back to a known string in production.
        raise RuntimeError("WEB_SESSION_SECRET is required when DEV_NO_AUTH is off")
    # Dev-only path: mint a fresh random secret per process so sessions
    # don't survive restarts (which is fine in dev), and never share a
    # well-known string between deployments.
    ephemeral = secrets.token_urlsafe(32)
    log.warning(
        "DEV_NO_AUTH=1 and no WEB_SESSION_SECRET set; using an ephemeral "
        "random session secret. Existing sessions will not survive restart."
    )
    return ephemeral


_serializer = URLSafeSerializer(_resolve_session_secret(), salt="serge.session")


def _load_session(request: Request) -> dict[str, Any]:
    raw = request.cookies.get(_SESSION_COOKIE)
    if not raw:
        return {}
    try:
        data = _serializer.loads(raw)
    except BadSignature:
        return {}
    return data if isinstance(data, dict) else {}


def _save_session(response: Response, data: dict[str, Any]) -> None:
    response.set_cookie(
        _SESSION_COOKIE,
        _serializer.dumps(data),
        httponly=True,
        samesite="lax",
        # Cookie must travel only over HTTPS in production. Set
        # WEB_INSECURE_COOKIES=1 to relax this for VPN-private HTTP
        # deployments where TLS isn't terminated locally.
        secure=not cfg.web_insecure_cookies,
        max_age=60 * 60 * 24 * 7,
    )


def _clear_session(response: Response) -> None:
    response.delete_cookie(_SESSION_COOKIE)


def _current_user(request: Request) -> Optional[str]:
    if cfg.web_dev_no_auth:
        return "dev"
    sess = _load_session(request)
    user = sess.get("user")
    return user if isinstance(user, str) and user else None


def _current_user_orgs(request: Request) -> list[str]:
    """Orgs the current user belongs to, cached in the signed session
    cookie at login time. Used to match provider_configs that grant
    access to a whole org. Returns [] in dev-no-auth mode."""
    if cfg.web_dev_no_auth:
        return []
    sess = _load_session(request)
    orgs = sess.get("orgs")
    if isinstance(orgs, list):
        return [o for o in orgs if isinstance(o, str)]
    return []


def _effective_user_orgs_for_repo(
    request: Request,
    response: Optional[Response],
    user: str,
    owner: str,
    repo: str,
) -> list[str]:
    """Return the user's effective orgs for matching configs on this
    repo: session-cached orgs plus any App-verified memberships among
    the ``allowed_orgs`` of candidate configs. This is the workaround
    for SAML-protected orgs (which never appear in the user's
    ``/user/orgs`` response, so the login-time cache is empty) and for
    legacy sessions minted before orgs were persisted.

    When new orgs are discovered, the merged list is written back to
    the session cookie so subsequent requests skip the App round-trip.
    """
    base = _current_user_orgs(request)
    if cfg.web_dev_no_auth or not (cfg.github_app_id and cfg.github_private_key):
        return base
    candidates = _store.allowed_orgs_for_repo(owner, repo)
    if not candidates:
        return base
    base_lc = {o.lower() for o in base}
    extra: list[str] = []
    for org in candidates:
        if org.lower() in base_lc:
            continue
        try:
            if user_is_org_member(cfg.github_app_id, cfg.github_private_key, org, user):
                extra.append(org)
        except Exception:  # noqa: BLE001
            log.warning(
                "App-based org membership check failed for %s in %s",
                user,
                org,
                exc_info=True,
            )
    if not extra:
        return base
    merged = list(dict.fromkeys([*base, *extra]))
    log.info("expanded session orgs for %s: %s -> %s", user, base, merged)
    if response is not None:
        sess = _load_session(request)
        sess["user"] = user
        sess["orgs"] = merged
        _save_session(response, sess)
    return merged


def _is_admin(user: Optional[str]) -> bool:
    """Admins (WEB_ADMIN_USERS) may view any user's review, not just their
    own. Logins are matched case-insensitively, mirroring the login
    allowlist."""
    return bool(user) and user.lower() in cfg.web_admin_users


def _user_is_allowed(login: str, orgs: list[str]) -> bool:
    if cfg.web_dev_no_auth:
        return True
    if login.lower() in cfg.web_allowed_users:
        return True
    if any(o.lower() in cfg.web_allowed_orgs for o in orgs):
        return True
    return False


# ---------------------------------------------------------------------------
# In-memory job registry. Each Job owns an asyncio.Queue the SSE endpoint
# consumes; the worker thread pushes events via call_soon_threadsafe.
# ---------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    user: str
    target_owner: str
    target_repo: str
    target_number: int
    trigger_comment: str
    llm_provider: str
    llm_api_base: str
    llm_model: Optional[str]
    created_at: float
    # In-memory only — never persisted, never returned through any API.
    # Picked from the matched provider_config at submit time so the
    # worker doesn't need to hit the store again. "" for reconstructed
    # finished jobs that won't be re-executed.
    llm_api_key: str = ""
    # Per-review override for the cumulative input-token budget. None means
    # "use the deployment default" (cfg.llm_max_input_tokens); 0 disables
    # the cap. In-memory only — consumed by the worker, never persisted.
    llm_max_input_tokens: Optional[int] = None
    # Per-job bearer token authenticating the runner's callback POSTs
    # (docker/kubernetes execution backends). Minted at launch, cleared when
    # the launcher thread returns. In-memory only — never persisted or returned.
    callback_token: Optional[str] = None
    # "web" for jobs the logged-in user submitted through the UI; "webhook"
    # for reviews kicked off by a GitHub comment. Webhook jobs have no
    # owning UI user, so any authenticated viewer may follow them.
    source: str = "web"
    # "review" (read-only PR reviewer) or "task" (write-capable /tasks flow).
    kind: str = "review"
    # For task jobs: the inbound spec and the published outcome.
    task_spec: Optional[dict[str, Any]] = None
    task_result: Optional[dict[str, Any]] = None
    # Agent-loop counters for the whole job (reviewer.session_record, folded
    # across candidates/rounds). Persisted at finish into ``session_json`` and
    # exported by GET /metrics — the only record of a session that survives the
    # 25-job retention.
    session: dict[str, Any] = field(default_factory=dict)
    # running | done | error | discarded | published | no_fix
    # Tasks end as "published" (a PR/commit landed) or "no_fix" (completed but
    # serge proposed no patch); reviews use done/published/discarded.
    status: str = "running"
    draft: Optional[ReviewDraft] = None
    review_edits: Optional[dict[str, Any]] = None
    published_draft: Optional[ReviewDraft] = None
    error: Optional[str] = None
    raw_llm_output: Optional[str] = None  # only set on parse-failure errors
    queue: "asyncio.Queue[dict[str, Any]]" = field(default_factory=asyncio.Queue)
    loop: Optional[asyncio.AbstractEventLoop] = None
    # Replay buffer so a client reconnecting (or arriving late) gets the
    # full console history instead of just events emitted after they
    # opened the EventSource.
    history: list[dict[str, Any]] = field(default_factory=list)
    history_lock: threading.Lock = field(default_factory=threading.Lock)
    # Monotonic per-event id, stamped in _push_event and emitted as the SSE
    # `id:` field. On reconnect the browser sends Last-Event-ID; the stream
    # skips replay events at/below it so a dropped-and-reconnected client
    # doesn't re-render the whole transcript (the "doubled lines" bug).
    event_seq: int = 0
    # Running tally of "noisy" (token/reasoning) entries currently in
    # history. Lets _push_event do bounded-FIFO eviction in O(1) average
    # instead of scanning the full history on every streaming chunk.
    noisy_history_count: int = 0


_jobs: dict[str, Job] = {}
_jobs_lock = threading.Lock()

# Persistent backing store. The in-memory `_jobs` dict is still used as
# a hot cache for live SSE streams (asyncio.Queue, event loop reference)
# — only running jobs strictly need to live here, but we keep finished
# jobs around too until process restart since the bound is tiny.
_store = JobStore(cfg.web_store_path)
_crashed = _store.mark_running_as_crashed()
if _crashed:
    log.warning(
        "Marked %d job(s) left in 'running' state as crashed (server restart)",
        _crashed,
    )

# Shared bare-clone + per-job worktree cache. One fetch per repo, cheap
# worktrees per review (see clone_cache.py / SCALE_UP_PLAN.md phase 3).
_clone_cache = CloneCache(cfg.web_clone_cache_dir)
# Jobs left mid-flight by a previous process are marked crashed above;
# their worktrees are orphaned, so clear them on startup.
_clone_cache.reset_worktrees()

# Same immediate-review webhook behavior as the legacy Flask app, now
# hosted by reviewbot-web at /webhook. Keep this separate from the staged
# review worker pool so a burst of GitHub comments cannot starve UI jobs.
_WEBHOOK_MAX_WORKERS = int(os.environ.get("WEBHOOK_MAX_WORKERS", "2"))
_WEBHOOK_REVIEW_POOL = ThreadPoolExecutor(
    max_workers=_WEBHOOK_MAX_WORKERS,
    thread_name_prefix="webhook-review-worker",
)

# Dedicated pool for the write-capable /tasks flow, kept separate from the
# webhook + UI review pools so a burst of task requests can't starve
# reviews (and vice-versa).
_TASK_MAX_WORKERS = int(os.environ.get("TASK_MAX_WORKERS", "2"))
_TASK_POOL = ThreadPoolExecutor(
    max_workers=_TASK_MAX_WORKERS,
    thread_name_prefix="task-worker",
)


def _verify_webhook_signature(body: bytes, header: str) -> bool:
    secret = cfg.github_webhook_secret
    if not secret or not header or not header.startswith("sha256="):
        return False
    mac = hmac.new(secret.encode(), body, hashlib.sha256)
    expected = "sha256=" + mac.hexdigest()
    return hmac.compare_digest(expected, header)


def _resolve_webhook_worker_cfg(
    req: ReviewRequest,
) -> Optional[tuple[Config, str, str, Optional[str]]]:
    """Resolve the LLM credentials a webhook review should run with.

    Matched on repo only — a webhook has no logged-in user to gate
    ``allowed_users`` / ``allowed_orgs`` on, so the App being installed on
    the repo is the authorization. Falls back to the global env config
    when no ``provider_config`` matches the repo. Returns
    ``(worker_cfg, provider, api_base, model)`` or ``None`` when no usable
    API key is available (misconfiguration — the caller skips the review).
    """
    matched = _store.find_provider_config_for_repo(owner=req.owner, repo=req.repo)
    if matched is not None:
        provider = matched["provider"]
        llm_api_key = (matched.get("api_key") or "").strip()
        llm_api_base = _api_base_for_provider(
            provider, custom_base=matched.get("api_base")
        )
        llm_model = (
            (matched.get("default_model") or "").strip()
            or _LLM_PROVIDER_DEFAULT_MODELS.get(provider, "")
            or cfg.llm_model
        )
        worker_cfg = dataclasses.replace(
            cfg,
            llm_api_key=llm_api_key,
            llm_api_base=llm_api_base,
            llm_model=llm_model,
            llm_bill_to=_llm_bill_to_for_provider(provider),
        )
    else:
        provider = _infer_llm_provider(cfg.llm_api_base)
        llm_api_key = cfg.llm_api_key.strip()
        llm_api_base = cfg.llm_api_base
        llm_model = cfg.llm_model
        worker_cfg = dataclasses.replace(cfg, llm_api_key=llm_api_key)
    if not llm_api_key:
        return None
    return worker_cfg, provider, llm_api_base, llm_model or None


def _bearer_token(request: Request) -> str:
    """Extract the bearer token from the Authorization header, or raise 401."""
    header = request.headers.get("authorization") or ""
    if not header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing_bearer_token")
    return header[7:].strip()


def _resolve_task_worker_cfg(
    owner: str, repo: str
) -> tuple[Config, str, str, Optional[str]]:
    """Resolve the LLM credentials a task should run with, requiring a
    provider_config that has opted this repo into the write-capable flow
    (``task_write_enabled``). Raises HTTPException(403) when no such config
    exists. Returns ``(worker_cfg, provider, api_base, model)``."""
    matched = _store.find_provider_config_for_repo(owner=owner, repo=repo)
    if matched is None or not matched.get("task_write_enabled"):
        raise HTTPException(
            status_code=403,
            detail=(
                f"The /tasks flow is not enabled for '{owner}/{repo}'. An admin "
                "must add a provider config for this repo with write access "
                "enabled at /admin."
            ),
        )
    provider = matched["provider"]
    llm_api_key = (matched.get("api_key") or "").strip()
    if not llm_api_key:
        raise HTTPException(
            status_code=403, detail="provider config for this repo has no API key"
        )
    llm_api_base = _api_base_for_provider(provider, custom_base=matched.get("api_base"))
    llm_model = (
        (matched.get("default_model") or "").strip()
        or _LLM_PROVIDER_DEFAULT_MODELS.get(provider, "")
        or cfg.llm_model
    )
    worker_cfg = dataclasses.replace(
        cfg,
        llm_api_key=llm_api_key,
        llm_api_base=llm_api_base,
        llm_model=llm_model,
        llm_bill_to=_llm_bill_to_for_provider(provider),
        llm_max_tokens=cfg.task_llm_max_tokens or cfg.llm_max_tokens,
        llm_max_input_tokens=(
            cfg.task_llm_max_input_tokens or cfg.llm_max_input_tokens
        ),
        tool_max_iterations=cfg.task_tool_max_iterations or cfg.tool_max_iterations,
        tool_max_iterations_strict=cfg.task_tool_max_iterations is not None,
        tool_result_window=(
            cfg.task_tool_result_window
            if cfg.task_tool_result_window is not None
            else cfg.tool_result_window
        ),
    )
    return worker_cfg, provider, llm_api_base, llm_model or None


def _run_webhook_review_worker(
    job: Job, worker_cfg: Config, installation_id: int, req: ReviewRequest
) -> None:
    """Run a webhook-triggered review on the dedicated webhook pool.

    Mirrors the UI worker (streaming events into the job so the review
    page can follow live), but auto-publishes the result to GitHub —
    there is no human in the loop to edit + publish a draft."""
    gh: Optional[GitHubClient] = None
    try:
        assert cfg.github_app_id and cfg.github_private_key
        token = installation_token(
            cfg.github_app_id, cfg.github_private_key, installation_id
        )
        gh = GitHubClient(token)

        def emit(kind: str, text: str) -> None:
            _push_event(job, kind, text)

        if req.inline is not None:
            # Inline follow-up: a focused reply on the comment thread. There is
            # no draft, so the page just streams the console. Kept in-process for
            # now (a small, distinct LLM+write path); podding it is future work.
            run_followup(worker_cfg, gh, req, chunk_callback=emit)
            job.status = "done"
            emit("step", "done")
            emit("done", "")
        elif cfg.review_execution != "inprocess":
            # Full review in a pod; serge auto-publishes on the callback
            # (job.source == "webhook"). Returns fast for the k8s backend.
            _launch_review_pod(job, worker_cfg, req, token)
        else:
            _execute_review(job, worker_cfg, gh, token, req, auto_publish=True)
    except _UnparseableLLMOutput as exc:
        # run_followup never raises this (it posts plain markdown); only
        # reachable on the follow-up path if the agentic loop misbehaves.
        job.status = "error"
        job.raw_llm_output = exc.content
        job.error = exc.user_message()
        if gh is not None:
            _post_webhook_failure_comment(
                gh, req, job.error, raw_output=job.raw_llm_output
            )
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    except AppNotInstalledError as exc:
        log.warning("App not installed for %s/%s (job %s)", exc.owner, exc.repo, job.id)
        job.status = "error"
        job.error = str(exc)
        if gh is not None:
            _post_webhook_failure_comment(gh, req, job.error)
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    except LLMResponseError as exc:
        log.warning(
            "LLM endpoint returned %d for webhook job %s: %s",
            exc.status_code,
            job.id,
            exc.body_preview[:400],
        )
        job.status = "error"
        job.error = _format_llm_error(exc)
        if gh is not None:
            _post_webhook_failure_comment(gh, req, job.error)
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    except Exception as exc:  # noqa: BLE001
        log.exception("webhook review worker crashed for job %s", job.id)
        job.status = "error"
        job.error = f"{type(exc).__name__}: review crashed (see server log)"
        if gh is not None:
            _post_webhook_failure_comment(gh, req, job.error)
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    finally:
        # Follow-ups stop here; full reviews already persisted inside
        # _execute_review's own finally. Persisting twice is harmless (the
        # second call just re-snapshots the terminal state).
        _persist_terminal(job)


def _infer_llm_provider(api_base: str) -> str:
    normalized = api_base.rstrip("/")
    for provider, base in _LLM_PROVIDER_BASES.items():
        if normalized == base or normalized == base.removesuffix("/v1"):
            return provider
    return _LLM_PROVIDER_CUSTOM


def _normalize_llm_base_url(raw: str) -> str:
    base = raw.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="bad_llm_base_url")
    return base


def _parse_max_input_tokens(payload: dict[str, Any]) -> Optional[int]:
    """Per-review override for the cumulative input-token budget. Returns
    ``None`` when the field is absent/blank (the worker then keeps the
    deployment default), ``0`` to disable the cap, or a positive int.
    Rejects negatives and non-integers with a 400."""
    raw = payload.get("llm_max_input_tokens")
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="bad_llm_max_input_tokens")
    if value < 0:
        raise HTTPException(status_code=400, detail="bad_llm_max_input_tokens")
    return value


def _parse_provider(payload: dict[str, Any]) -> str:
    default_provider = _infer_llm_provider(cfg.llm_api_base)
    provider = (payload.get("llm_provider") or default_provider).strip().lower()
    if provider not in (
        _LLM_PROVIDER_HF,
        _LLM_PROVIDER_OPENAI,
        _LLM_PROVIDER_ANTHROPIC,
        _LLM_PROVIDER_CUSTOM,
    ):
        raise HTTPException(status_code=400, detail="bad_llm_provider")
    return provider


# A repo pattern is either an exact "owner/repo" or "owner/*". Both
# pieces follow GitHub's name rules (alphanumerics plus . _ -). The
# wildcard is a literal "*", not a glob, so the matcher stays trivial.
_REPO_PATTERN_RE = re.compile(r"^[A-Za-z0-9._-]+/([A-Za-z0-9._-]+|\*)$")
_VALID_PROVIDERS = (
    _LLM_PROVIDER_HF,
    _LLM_PROVIDER_OPENAI,
    _LLM_PROVIDER_ANTHROPIC,
    _LLM_PROVIDER_CUSTOM,
)


def _parse_provider_config_payload(
    payload: dict[str, Any], *, require_api_key: bool
) -> dict[str, Any]:
    provider = (payload.get("provider") or "").strip().lower()
    if provider not in _VALID_PROVIDERS:
        raise HTTPException(status_code=400, detail="bad_provider")
    api_key = payload.get("api_key")
    if require_api_key:
        if not isinstance(api_key, str) or not api_key.strip():
            raise HTTPException(status_code=400, detail="api_key_required")
        api_key = api_key.strip()
    elif api_key is not None:
        if not isinstance(api_key, str):
            raise HTTPException(status_code=400, detail="api_key_must_be_string")
        api_key = api_key.strip() or None
    repo_pattern = (payload.get("repo_pattern") or "").strip()
    if not _REPO_PATTERN_RE.match(repo_pattern):
        raise HTTPException(status_code=400, detail="bad_repo_pattern")
    api_base_raw = (payload.get("api_base") or "").strip()
    api_base: Optional[str] = None
    if provider == _LLM_PROVIDER_CUSTOM:
        if not api_base_raw:
            raise HTTPException(status_code=400, detail="api_base_required_for_custom")
        api_base = _normalize_llm_base_url(api_base_raw)
    default_model = (payload.get("default_model") or "").strip() or None
    allowed_users = _parse_login_list(payload.get("allowed_users"), "allowed_users")
    allowed_orgs = _parse_login_list(payload.get("allowed_orgs"), "allowed_orgs")
    if not allowed_users and not allowed_orgs:
        raise HTTPException(
            status_code=400,
            detail="allowed_users_or_orgs_required",
        )
    task_write_enabled = _coerce_bool(payload.get("task_write_enabled"))
    return {
        "provider": provider,
        "api_key": api_key,
        "repo_pattern": repo_pattern,
        "api_base": api_base,
        "default_model": default_model,
        "allowed_users": allowed_users,
        "allowed_orgs": allowed_orgs,
        "task_write_enabled": task_write_enabled,
    }


def _coerce_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return False


def _parse_login_list(raw: Any, field_name: str) -> list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",")]
    elif isinstance(raw, list):
        items = []
        for item in raw:
            if not isinstance(item, str):
                raise HTTPException(
                    status_code=400, detail=f"{field_name}_must_be_string_list"
                )
            items.append(item.strip())
    else:
        raise HTTPException(
            status_code=400, detail=f"{field_name}_must_be_string_or_list"
        )
    cleaned: list[str] = []
    for item in items:
        if not item:
            continue
        if not _GH_NAME_RE.match(item):
            raise HTTPException(
                status_code=400,
                detail=f"{field_name}_contains_invalid_login",
            )
        cleaned.append(item.lower())
    # De-dup while preserving order.
    seen: set[str] = set()
    deduped: list[str] = []
    for item in cleaned:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _provider_config_summary(row: dict[str, Any]) -> dict[str, Any]:
    """Scrub api_key before returning to the UI — replaced with a
    short non-reversible hint so admins can tell which row a key
    belongs to without exposing the secret."""
    raw_key = row.get("api_key") or ""
    if raw_key:
        # Show only the last 3 chars as a fingerprint so an admin can spot a
        # stale row without leaking the secret. Short keys (<6 chars) show
        # no tail.
        key_hint = f"...{raw_key[-3:]}" if len(raw_key) >= 6 else "set"
    else:
        key_hint = ""
    return {
        "id": row["id"],
        "provider": row["provider"],
        "api_base": row.get("api_base") or "",
        "default_model": row.get("default_model") or "",
        "repo_pattern": row["repo_pattern"],
        "allowed_users": row.get("allowed_users") or [],
        "allowed_orgs": row.get("allowed_orgs") or [],
        "task_write_enabled": bool(row.get("task_write_enabled")),
        "created_by": row.get("created_by") or "",
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "api_key_status": key_hint,
    }


def _api_base_for_provider(provider: str, custom_base: Optional[str]) -> str:
    """Resolve the base URL for a provider. Built-ins are looked up
    from the static table; custom uses the per-config api_base. Falls
    back to cfg.llm_api_base only when nothing else is available, so
    older deployments don't break mid-rollout."""
    if provider == _LLM_PROVIDER_CUSTOM:
        raw_base = (custom_base or "").strip()
        if not raw_base:
            default_provider = _infer_llm_provider(cfg.llm_api_base)
            raw_base = (
                cfg.llm_api_base if default_provider == _LLM_PROVIDER_CUSTOM else ""
            )
        if not raw_base:
            raise HTTPException(status_code=400, detail="llm_base_url_required")
        return _normalize_llm_base_url(raw_base)
    return _LLM_PROVIDER_BASES[provider]


def _llm_bill_to_for_provider(provider: str) -> Optional[str]:
    return cfg.llm_bill_to if provider == _LLM_PROVIDER_HF else None


def _egress_llm_bases() -> list[str]:
    """Every LLM host a pod-based review might dial: the built-in provider
    bases, the deployment default, and every provider_config's base (custom
    included). Feeds the serge-egress allowlist so reviews reach their provider
    through the egress firewall."""
    bases = set(_LLM_PROVIDER_BASES.values())
    if cfg.llm_api_base:
        bases.add(cfg.llm_api_base)
    try:
        rows = _store.list_provider_configs()
    except Exception:  # noqa: BLE001 - allowlist upkeep must never break serge
        log.warning("egress allowlist: could not list provider configs", exc_info=True)
        rows = []
    for row in rows:
        api_base = (row.get("api_base") or "").strip()
        if api_base:
            bases.add(api_base)
        else:
            provider = row.get("provider") or ""
            if provider in _LLM_PROVIDER_BASES:
                bases.add(_LLM_PROVIDER_BASES[provider])
    return sorted(bases)


def _sync_egress_allowlist() -> None:
    """Keep the serge-egress proxy allowlist current with the configured LLM
    hosts. No-op unless reviews/tasks run in kubernetes pods behind that proxy
    (``task_egress_name`` set). Blocking (k8s I/O) and fail-soft."""
    if not cfg.task_egress_name:
        return
    if "kubernetes" not in (cfg.task_execution, cfg.review_execution):
        return
    sync_egress_allowlist(
        _egress_llm_bases(),
        egress_name=cfg.task_egress_name,
        namespace=cfg.task_k8s_namespace,
    )


def _spawn_egress_sync() -> None:
    """Run the allowlist sync off the request/event loop — it does blocking k8s
    calls and a Deployment rollout we don't want to wait on."""
    if not cfg.task_egress_name:
        return
    threading.Thread(
        target=_sync_egress_allowlist, name="egress-allowlist-sync", daemon=True
    ).start()


def _prune_store() -> None:
    """Keep only the most recent ``web_job_retention`` jobs globally.
    Called on each new submission so we don't need a background sweeper."""
    pruned = _store.prune(cfg.web_job_retention)
    if pruned:
        log.info("Pruned %d old job(s) (retention=%d)", pruned, cfg.web_job_retention)


# Per-kind cap on the replay buffer. "token" and "reasoning" are emitted
# once per LLM streaming chunk and can easily reach 10^5 entries on a
# huge PR (e.g. transformers#44794), which then drowns the SSE replay and
# freezes the page on reload. Structural events ("log", "step", "tool",
# "error", "metrics", "done") are inherently bounded by the agentic loop
# turn count, so they stay unbounded. The cap is FIFO — newer chunks
# evict older ones, since the tail is more relevant on reload.
_NOISY_KINDS = frozenset({"token", "reasoning"})
_NOISY_HISTORY_CAP = 2000


def _push_event(job: Job, kind: str, text: str) -> None:
    """Thread-safe push from the worker thread into the job's queue.
    Also appends to the replay buffer so late SSE subscribers get the
    full transcript."""
    with job.history_lock:
        seq = job.event_seq
        job.event_seq += 1
        event = {"kind": kind, "text": text, "ts": time.time(), "seq": seq}
        job.history.append(event)
        if kind in _NOISY_KINDS:
            job.noisy_history_count += 1
            if job.noisy_history_count > _NOISY_HISTORY_CAP:
                for i, e in enumerate(job.history):
                    if e["kind"] in _NOISY_KINDS:
                        del job.history[i]
                        job.noisy_history_count -= 1
                        break
    if job.loop is not None:
        job.loop.call_soon_threadsafe(job.queue.put_nowait, event)


def _session_with_outcome(job: Job) -> dict[str, Any]:
    """The job's session record, stamped with the status it finished on.

    Every label the metrics endpoint exports has to be immutable for the life of
    a job, or the same job forks into a second Prometheus series and shows up
    twice in any table over a window that straddles the change. Status is the one
    that moves: a review is ``done`` until a human publishes it, and then it is
    ``published``. Freezing it here — the store's session write is first-wins —
    keeps the exported label stable, and it is the more honest reading anyway:
    the session ended when the loop did, not when someone clicked publish."""
    # A missing session means the runner never reported. For an errored job that
    # is a killed or crashed runner, whose spend is UNKNOWN — recording it as
    # `no_llm_turns` (the cheap "never ran the loop" outcome) is wrong data, not
    # missing data, and it is the metric this repo's own analysis reads.
    session = job.session or no_llm_session_record(
        STOP_RUNNER_LOST if job.status == "error" else STOP_NO_LLM_TURNS
    )
    # Stamped onto the Job, not a copy: _persist_terminal runs again when a human
    # publishes a draft, and re-stamping there would move the label after all.
    session.setdefault("outcome", job.status)
    job.session = session
    return session


def _persist_terminal(job: Job) -> None:
    """Snapshot a finished job into the store so it survives a restart."""
    with job.history_lock:
        history_copy = list(job.history)
    try:
        _store.save_terminal(
            job.id,
            status=job.status,
            error=job.error,
            raw_llm_output=job.raw_llm_output,
            draft=job.draft,
            history=history_copy,
            session=_session_with_outcome(job),
        )
        if job.published_draft is not None:
            _store.save_published_review(
                job.id,
                edits=job.review_edits,
                published_draft=job.published_draft,
            )
    except Exception:  # noqa: BLE001
        log.exception("failed to persist terminal state for job %s", job.id)


def _post_webhook_failure_comment(
    gh: GitHubClient,
    req: ReviewRequest,
    message: str,
    *,
    raw_output: Optional[str] = None,
) -> None:
    body = f"⚠️ Serge review failed: {message}"
    if raw_output:
        body += f"\n\n```\n{raw_output[:3000]}\n```"
    try:
        if req.inline is not None:
            gh.reply_to_review_comment(
                req.owner, req.repo, req.number, req.inline.comment_id, body
            )
        else:
            gh.post_issue_comment(req.owner, req.repo, req.number, body)
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "failed to post webhook failure comment for %s/%s#%d: %s",
            req.owner,
            req.repo,
            req.number,
            exc,
        )


def _execute_review(
    job: Job,
    worker_cfg: Config,
    gh: GitHubClient,
    token: str,
    req: ReviewRequest,
    *,
    auto_publish: bool,
) -> None:
    """Shared review pipeline for both UI and webhook jobs.

    Shallow-clones the PR head so the LLM gets browse tools, runs
    prepare_review streaming events back to the SSE consumer, then either
    stops at the draft (``auto_publish=False`` — UI flow, a human edits +
    publishes) or posts the review immediately (``auto_publish=True`` —
    webhook flow, no human in the loop). Owns its own checkout cleanup +
    terminal persistence in a finally block."""
    checkout: Optional[Checkout] = None
    try:
        # Check out the PR head so the LLM has browse tools (matches Action
        # mode, which gets a checkout via actions/checkout). Backed by the
        # shared clone cache: a worktree off a per-repo bare clone, not a
        # cold clone. If it fails we still run the review — just without tools.
        if not _bool_env_safe("WEB_DISABLE_CHECKOUT", False):
            _push_event(job, "step", "clone")
            _push_event(job, "log", "Preparing PR checkout…")
            t0 = time.monotonic()
            checkout = _clone_cache.acquire(
                token,
                job.target_owner,
                job.target_repo,
                job.target_number,
                job_id=job.id,
                depth=cfg.web_clone_depth,
            )
            if checkout:
                _push_event(
                    job,
                    "log",
                    f"Checkout ready in {time.monotonic() - t0:.1f}s ({checkout.path})",
                )
                worker_cfg = dataclasses.replace(
                    worker_cfg, repo_checkout_path=checkout.path
                )
            else:
                _push_event(
                    job,
                    "log",
                    "Checkout failed; continuing without browse tools",
                )

        draft = prepare_review(
            worker_cfg,
            gh,
            req,
            chunk_callback=lambda kind, text: _push_event(job, kind, text),
        )
        if draft is None:
            job.status = "done"
            job.error = "no reviewable diff (notice was posted to the PR)"
            _push_event(job, "step", "error")
            _push_event(job, "error", job.error)
            _push_event(job, "done", "")
            return
        job.draft = draft
        job.session = draft.session
        if auto_publish:
            _push_event(job, "log", "Publishing review to GitHub…")
            # Store the effective draft publish_review actually posted (e.g.
            # APPROVE downgraded to COMMENT) so the audit log doesn't claim
            # an approval GitHub never received.
            job.published_draft = publish_review(
                worker_cfg, gh, draft, edits=ReviewEdits(event="COMMENT")
            )
            job.status = "published"
            _push_event(
                job,
                "log",
                f"Published review: {len(job.published_draft.comments)} inline "
                f"comment(s), event={job.published_draft.event}",
            )
        else:
            job.status = "done"
            _push_event(
                job,
                "log",
                f"Draft ready: {len(draft.comments)} inline comment(s), "
                f"event={draft.event}",
            )
        _push_event(job, "step", "done")
        _push_event(job, "done", "")
    except _UnparseableLLMOutput as exc:
        job.session = merge_session_records(job.session, getattr(exc, "session", None))
        job.status = "error"
        job.raw_llm_output = exc.content
        job.error = exc.user_message()
        if auto_publish:
            _post_webhook_failure_comment(
                gh, req, job.error, raw_output=job.raw_llm_output
            )
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    except EmptyReviewError as exc:
        # The model produced nothing publishable. A real failure, not a crash:
        # report it as one rather than posting an empty review to the PR.
        log.warning("review %s produced nothing publishable: %s", job.id, exc)
        job.status = "error"
        job.error = exc.user_message()
        if auto_publish:
            _post_webhook_failure_comment(gh, req, job.error)
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    except AppNotInstalledError as exc:
        # Expected failure mode — the App isn't installed on the target
        # repo. Surface the actionable message verbatim instead of the
        # generic "see server log".
        log.warning("App not installed for %s/%s (job %s)", exc.owner, exc.repo, job.id)
        job.status = "error"
        job.error = str(exc)
        if auto_publish:
            _post_webhook_failure_comment(gh, req, job.error)
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    except LLMResponseError as exc:
        log.warning(
            "LLM endpoint returned %d for job %s: %s",
            exc.status_code,
            job.id,
            exc.body_preview[:400],
        )
        job.status = "error"
        job.error = _format_llm_error(exc)
        if auto_publish:
            _post_webhook_failure_comment(gh, req, job.error)
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    except Exception as exc:  # noqa: BLE001
        log.exception("review worker crashed for job %s", job.id)
        job.status = "error"
        # Exception messages occasionally echo upstream response bodies
        # that may contain auth tokens (e.g. httpx HTTPError). Don't ship
        # the raw repr to the SSE client — the full traceback is in the
        # server log via log.exception above.
        job.error = f"{type(exc).__name__}: review crashed (see server log)"
        if auto_publish:
            _post_webhook_failure_comment(gh, req, job.error)
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
    finally:
        # Drop this job's worktree + branch; the bare repo and its objects
        # stay warm for the next review on the same repo.
        _clone_cache.release(checkout)
        # Snapshot the final state into SQLite. Every terminal branch
        # above sets job.status to a non-'running' value, so this also
        # clears the 'running' marker we'd otherwise reap on next restart.
        _persist_terminal(job)


def _run_review_worker(job: Job) -> None:
    """UI entry point. Runs in a background thread: pulls an installation
    token for the target repo, builds the review request from the job, and
    delegates to _execute_review (which streams + stops at the draft for a
    human to edit + publish)."""
    assert cfg.github_app_id and cfg.github_private_key
    try:
        installation_id = installation_id_for_repo(
            cfg.github_app_id,
            cfg.github_private_key,
            job.target_owner,
            job.target_repo,
        )
        token = installation_token(
            cfg.github_app_id, cfg.github_private_key, installation_id
        )
        gh = GitHubClient(token)
    except Exception as exc:  # noqa: BLE001
        # Token / installation lookup failed before we could even start.
        # Mark the job errored + persist so it doesn't hang in 'running'.
        if isinstance(exc, AppNotInstalledError):
            log.warning(
                "App not installed for %s/%s (job %s)", exc.owner, exc.repo, job.id
            )
            job.error = str(exc)
        else:
            log.exception("review worker setup failed for job %s", job.id)
            job.error = f"{type(exc).__name__}: review crashed (see server log)"
        job.status = "error"
        _push_event(job, "step", "error")
        _push_event(job, "error", job.error)
        _push_event(job, "done", "")
        _persist_terminal(job)
        return
    req = ReviewRequest(
        owner=job.target_owner,
        repo=job.target_repo,
        number=job.target_number,
        trigger_comment_id=0,
        trigger_comment_body=job.trigger_comment,
        commenter=job.user,
    )
    worker_cfg = dataclasses.replace(
        cfg,
        llm_api_base=job.llm_api_base,
        llm_api_key=job.llm_api_key,
        llm_model=job.llm_model,
        llm_bill_to=_llm_bill_to_for_provider(job.llm_provider),
        llm_billing_session_id=_billing_session_id(job),
    )
    if job.llm_max_input_tokens is not None:
        worker_cfg = dataclasses.replace(
            worker_cfg, llm_max_input_tokens=job.llm_max_input_tokens
        )
    if cfg.review_execution != "inprocess":
        # Run the review in an isolated pod; it streams the draft back over the
        # callback and serge publishes on the human's approval (Phase 3).
        _launch_review_pod(job, worker_cfg, req, token)
        return
    _execute_review(job, worker_cfg, gh, token, req, auto_publish=False)


def _run_task_worker(job: Job, worker_cfg: Config, req: TaskRequest) -> None:
    """Run a write-capable task on the dedicated task pool: check out the
    base (or serge fix branch), run the agentic loop to produce a patch,
    then commit it and open/update a PR. Streams events into the job so the
    /tasks page can follow live."""
    checkout: Optional[Checkout] = None

    def emit(kind: str, text: str) -> None:
        _push_event(job, kind, text)

    try:
        assert cfg.github_app_id and cfg.github_private_key
        installation_id = installation_id_for_repo(
            cfg.github_app_id, cfg.github_private_key, req.owner, req.repo
        )
        token = installation_token(
            cfg.github_app_id, cfg.github_private_key, installation_id
        )
        gh = GitHubClient(token)

        existing_diff: Optional[str] = None
        if req.mode == "existing_pr":
            emit("step", "resolve")
            head_branch = resolve_existing_pr(gh, req, worker_cfg)
            emit(
                "log",
                f"Targeting serge branch {head_branch} (PR #{req.pr_number}), "
                f"base {req.base_ref}",
            )
            ref_to_checkout = head_branch
            try:
                pr_files = gh.get_pr_files(req.owner, req.repo, req.pr_number or 0)
                existing_diff = format_pr_files_diff(pr_files)
            except Exception:  # noqa: BLE001
                log.debug("could not fetch prior-attempt diff", exc_info=True)
        else:
            ref_to_checkout = req.base_ref

        emit("step", "clone")
        emit("log", f"Checking out {req.owner}/{req.repo}@{ref_to_checkout}…")
        t0 = time.monotonic()
        checkout = _clone_cache.acquire_ref(
            token,
            req.owner,
            req.repo,
            ref_to_checkout,
            job_id=job.id,
            depth=cfg.web_clone_depth,
            standalone=cfg.needs_isolated_checkout,
        )
        if checkout is None:
            raise TaskError(
                f"could not check out {req.owner}/{req.repo}@{ref_to_checkout}",
                status_code=502,
            )
        emit("log", f"Checkout ready in {time.monotonic() - t0:.1f}s")
        worker_cfg = dataclasses.replace(worker_cfg, repo_checkout_path=checkout.path)

        # Before any LLM work: prove the normalize gate can be passed at all.
        # Raises NormalizeGateBroken when the runner image has drifted from the
        # target repo's `main` — a full task's bill for an unwinnable gate is
        # what this costs otherwise (see tasks.check_task_preflight).
        check_task_preflight(
            worker_cfg,
            checkout=checkout,
            clone_cache=_clone_cache,
            emit=emit,
        )

        candidate_reqs = task_candidate_requests(req)
        last_no_change: Optional[TaskResult] = None
        result: Optional[TaskResult] = None
        for index, candidate_req in enumerate(candidate_reqs, start=1):
            if len(candidate_reqs) > 1:
                emit(
                    "log",
                    f"Starting candidate {index}/{len(candidate_reqs)} in a fresh LLM cycle",
                )
            try:
                attempt_result = prepare_and_publish_candidate(
                    worker_cfg,
                    gh,
                    candidate_req,
                    checkout=checkout,
                    clone_cache=_clone_cache,
                    existing_diff=existing_diff,
                    job_id=job.id,
                    emit=emit,
                )
            except TaskError as exc:
                if exc.status_code == 422 and index < len(candidate_reqs):
                    emit(
                        "log",
                        f"Candidate {index}/{len(candidate_reqs)} did not produce "
                        f"an applicable patch: {exc}. Moving to the next group.",
                    )
                    continue
                raise
            job.session = merge_session_records(job.session, attempt_result.session)
            if attempt_result.no_change and index < len(candidate_reqs):
                last_no_change = attempt_result
                emit(
                    "log",
                    f"Candidate {index}/{len(candidate_reqs)} produced no fix. "
                    "Moving to the next group.",
                )
                continue
            result = attempt_result
            break
        if result is None:
            result = last_no_change or TaskResult(
                mode=req.mode,
                no_change=True,
                message="No candidate produced a safe fix.",
            )
        job.task_result = result.to_json()
        _store.save_task_result(job.id, _json.dumps(job.task_result))
        # A task only counts as "published" when serge actually wrote to GitHub
        # (opened a PR or pushed a follow-up commit). When the LLM proposes no
        # safe patch the task still completes cleanly but produces nothing —
        # surface that as "no_fix" so the journal/dashboard doesn't conflate a
        # group serge couldn't fix with one that produced a PR.
        job.status = (
            "awaiting_approval"
            if result.awaiting_approval
            else ("no_fix" if result.no_change else "published")
        )
        emit("log", result.message)
        emit("step", "done")
        emit("done", "")
    except TaskError as exc:
        log.warning("task %s rejected: %s", job.id, exc)
        job.session = merge_session_records(job.session, getattr(exc, "session", None))
        job.status = "error"
        job.error = str(exc)
        emit("step", "error")
        emit("error", job.error)
        emit("done", "")
    except _UnparseableLLMOutput as exc:
        # Three of ten tasks in the measured window died here; these are the
        # sessions whose counters matter most, so keep what the loop spent.
        job.session = merge_session_records(job.session, getattr(exc, "session", None))
        job.status = "error"
        job.raw_llm_output = exc.content
        job.error = exc.user_message()
        emit("step", "error")
        emit("error", job.error)
        emit("done", "")
    except AppNotInstalledError as exc:
        log.warning(
            "App not installed for %s/%s (task %s)", exc.owner, exc.repo, job.id
        )
        job.status = "error"
        job.error = str(exc)
        emit("step", "error")
        emit("error", job.error)
        emit("done", "")
    except LLMResponseError as exc:
        log.warning("LLM endpoint returned %d for task %s", exc.status_code, job.id)
        job.status = "error"
        job.error = _format_llm_error(exc)
        emit("step", "error")
        emit("error", job.error)
        emit("done", "")
    except requests.HTTPError as exc:
        # GitHub REST failure (e.g. 403 on create_blob when the App lacks
        # Contents: write). The message is GitHub's own response — safe and
        # actionable — so surface it instead of the generic crash text.
        log.warning("task %s GitHub API error: %s", job.id, exc)
        job.status = "error"
        job.error = _format_github_http_error(exc)
        emit("step", "error")
        emit("error", job.error)
        emit("done", "")
    except Exception as exc:  # noqa: BLE001
        log.exception("task worker crashed for job %s", job.id)
        job.status = "error"
        job.error = f"{type(exc).__name__}: task crashed (see server log)"
        emit("step", "error")
        emit("error", job.error)
        emit("done", "")
    finally:
        _notify_task_finished(worker_cfg, req, job)
        _post_comment_revision_outcome(req, job)
        _clone_cache.release(checkout)
        _persist_terminal(job)


# ---------------------------------------------------------------------------
# Non-blocking pod-task lifecycle (SERGE_ORCHESTRATOR_PODS_PLAN.md Phase 1).
# The kubernetes backend launches the Job and returns immediately — no serge
# thread is parked for the pod's lifetime. Terminal state arrives via the
# callback (happy path) or the Job watcher (crash path); a single idempotent
# finalize runs notify + persist exactly once, whichever trigger fires first.
# The docker backend stays blocking (local/dev, low concurrency) and needs no
# watcher — serge runs without kube exactly as before.
# ---------------------------------------------------------------------------
_POD_WATCH_INTERVAL = 5.0  # seconds between watcher polls
# After a Job goes terminal we wait this long for an in-flight terminal callback
# before declaring a crash — the runner POSTs its callback just before exiting.
_POD_TERMINAL_GRACE = 12.0


@dataclasses.dataclass
class _PodTask:
    job: Job
    worker_cfg: Config
    req: TaskRequest
    backend: str  # "docker" | "kubernetes"
    job_name: str = ""
    namespace: str = ""
    deadline: float = 0.0  # monotonic hard-timeout backstop
    terminal_since: Optional[float] = None
    finalized: bool = False


_pod_tasks: dict[str, _PodTask] = {}
_pod_tasks_lock = threading.Lock()


def _finalize_task(job_id: str) -> bool:
    """Run terminal notify + persist for a pod task exactly once. Safe to call
    from the callback endpoint, the docker launcher thread, and the Job watcher
    concurrently — the first caller wins. Returns True if it performed the
    finalize."""
    with _pod_tasks_lock:
        task = _pod_tasks.get(job_id)
        if task is None or task.finalized:
            return False
        task.finalized = True
    job = task.job
    job.callback_token = None
    # Slack task-finished notification is task-only (reviews use the UI/SSE and
    # carry a ReviewRequest, which has no notification fields).
    if job.kind == "task":
        _notify_task_finished(task.worker_cfg, task.req, job)
        _post_comment_revision_outcome(task.req, job)
    _persist_terminal(job)
    return True


def _untrack_pod_task(job_id: str) -> None:
    with _pod_tasks_lock:
        _pod_tasks.pop(job_id, None)


def _reconcile_pod_task(task: _PodTask) -> None:
    """Watcher step for one kubernetes pod task (runs in a worker thread).

    Happy path: the callback already set a terminal status + finalized; here we
    just reap the Job. Crash path: the Job reached a terminal state while serge's
    job is still ``running`` and no callback landed within the grace window — mark
    it errored, finalize, reap. Deletion is best-effort (``ttlSecondsAfterFinished``
    on the Job is the backstop)."""
    if task.backend != "kubernetes" or not task.job_name:
        return  # docker, or k8s Job not created yet
    job = task.job
    now = time.monotonic()

    if task.finalized:
        cleanup_task_job(task.job_name, task.namespace)
        _untrack_pod_task(job.id)
        return

    try:
        outcome = poll_task_job(task.job_name, task.namespace)
    except K8sSandboxError:
        log.warning("watcher: could not poll task Job %s", task.job_name, exc_info=True)
        if now > task.deadline:
            _reconcile_crash(task, "task runner did not finish in time")
        return

    if outcome is None:
        if now > task.deadline:
            _reconcile_crash(task, "task runner did not finish in time")
        return

    # Job is terminal. If the callback already recorded a terminal status,
    # finalize + reap. Otherwise give an in-flight callback the grace window
    # before declaring a crash.
    if job.status != "running":
        _finalize_task(job.id)
        cleanup_task_job(task.job_name, task.namespace)
        _untrack_pod_task(job.id)
        return
    if task.terminal_since is None:
        task.terminal_since = now
        return
    if now - task.terminal_since < _POD_TERMINAL_GRACE:
        return
    exit_code, tail = collect_task_result(task.job_name, task.namespace)
    message = f"task runner exited without reporting (exit code {exit_code})"
    if tail.strip():
        # Surface the pod's log tail so the crash cause is visible on the job
        # itself, without a live repro against the (already-reaped) pod.
        message = f"{message}\n--- runner log tail ---\n{tail.strip()}"
    _reconcile_crash(task, message)


def _reconcile_crash(task: _PodTask, message: str) -> None:
    """Mark a task errored (if still running), finalize, and reap its Job."""
    job = task.job
    if job.status == "running":
        log.warning("task %s reconciled to error by watcher: %s", job.id, message)
        job.status = "error"
        job.error = message
        _push_event(job, "step", "error")
        _push_event(job, "error", message)
        _push_event(job, "done", "")
    _finalize_task(job.id)
    if task.job_name:
        cleanup_task_job(task.job_name, task.namespace)
    _untrack_pod_task(job.id)


def _launch_task_pod(job: Job, worker_cfg: Config, req: TaskRequest) -> None:
    """Out-of-process launcher for the write-capable /tasks flow.

    serge mints the short-lived GitHub installation token + a per-job callback
    token, builds the task spec, and starts a per-task runner. The runner runs
    the whole loop + in-process normalize and streams every event and the
    terminal outcome back to ``POST /internal/tasks/{id}/events``.

    Kubernetes is **non-blocking**: the Job is created and this returns — the
    callback (happy path) or the Job watcher (crash) reconciles + finalizes, so
    concurrency is bounded by the cluster, not by the launcher pool. Docker stays
    blocking (local/dev; no watcher needed), so serge runs without kube as
    before. Terminal notify + persist run once via :func:`_finalize_task`."""

    def emit(kind: str, text: str) -> None:
        _push_event(job, kind, text)

    def fail(message: str) -> None:
        job.status = "error"
        job.error = message
        emit("step", "error")
        emit("error", message)
        emit("done", "")

    task = _PodTask(
        job=job,
        worker_cfg=worker_cfg,
        req=req,
        backend=cfg.task_execution,
        deadline=time.monotonic() + (cfg.task_runner_timeout or 3600) + 60,
    )
    with _pod_tasks_lock:
        _pod_tasks[job.id] = task

    try:
        if cfg.task_execution not in ("docker", "kubernetes"):
            raise TaskError(
                f"task_execution={cfg.task_execution!r} is not a launcher backend",
                status_code=501,
            )
        if not cfg.task_runner_image:
            raise TaskError("TASK_RUNNER_IMAGE is not configured", status_code=500)
        if not cfg.task_callback_base_url:
            raise TaskError("TASK_CALLBACK_BASE_URL is not configured", status_code=500)

        assert cfg.github_app_id and cfg.github_private_key
        installation_id = installation_id_for_repo(
            cfg.github_app_id, cfg.github_private_key, req.owner, req.repo
        )
        token = installation_token(
            cfg.github_app_id, cfg.github_private_key, installation_id
        )
        callback_token = secrets.token_urlsafe(32)
        job.callback_token = callback_token

        spec = build_spec(
            job_id=job.id,
            request=dataclasses.asdict(req),
            github_token=token,
            llm={
                "api_base": worker_cfg.llm_api_base,
                "api_key": worker_cfg.llm_api_key,
                "model": worker_cfg.llm_model,
                "bill_to": worker_cfg.llm_bill_to,
                "stream": worker_cfg.llm_stream,
            },
            config=runner_config(worker_cfg),
            callback_url=(
                f"{cfg.task_callback_base_url}/internal/tasks/{job.id}/events"
            ),
            callback_token=callback_token,
            token_url=(
                f"{cfg.task_callback_base_url}/internal/tasks/{job.id}/github-token"
            ),
        )
        # serge#126: prefer the toolchain-refreshed build of this serge commit
        # when the refresh workflow has published one; else the pinned image.
        resolved = resolve_runner_image(
            cfg.task_runner_image, cfg.task_runner_toolchain_suffix
        )
        runner_image = resolved.image
        emit("step", "launch")
        if resolved.note:
            emit("log", resolved.note)
        emit(
            "log",
            f"Launching task runner ({cfg.task_execution}: {runner_image})…",
        )

        if cfg.task_execution == "kubernetes":
            # Non-blocking: create the Job + Secret and return. The runner
            # streams its outcome via the callback; the watcher reconciles a
            # crash. No serge thread is parked for the pod's lifetime.
            job_name, namespace = create_kubernetes(
                spec,
                K8sLaunchOptions(
                    image=runner_image,
                    namespace=cfg.task_k8s_namespace,
                    service_account=cfg.task_k8s_service_account,
                    node_selector=parse_node_selector(cfg.task_k8s_node_selector),
                    proxy=cfg.task_runner_proxy,
                    no_proxy=cfg.task_runner_no_proxy,
                    memory=cfg.task_runner_memory,
                ),
                timeout=cfg.task_runner_timeout,
            )
            with _pod_tasks_lock:
                task.job_name = job_name
                task.namespace = namespace
            emit(
                "log",
                f"Runner pod {job_name} created; waiting for it to schedule + "
                "pull the image (can take ~1–2 min on a cold node)…",
            )
            return  # watcher + callback own the rest

        # docker: blocking (local/dev path; low concurrency). Hold the pool
        # thread until the container exits, then reconcile a crash + finalize.
        code, _out = launch_docker(
            spec,
            DockerLaunchOptions(
                image=runner_image,
                network=cfg.task_runner_network,
                proxy=cfg.task_runner_proxy,
                memory=cfg.task_runner_memory,
                name=f"serge-task-{job.id[:12]}",
            ),
            wait=True,
            timeout=cfg.task_runner_timeout,
        )
        if job.status == "running":
            log.warning(
                "task %s runner exited (code=%s) with no terminal callback",
                job.id,
                code,
            )
            fail(f"task runner exited without reporting (exit code {code})")
    except (TaskError, AppNotInstalledError, K8sSandboxError) as exc:
        log.warning("task %s launch failed: %s", job.id, exc)
        fail(str(exc))
    except subprocess.TimeoutExpired:
        log.warning(
            "task %s runner timed out after %ss", job.id, cfg.task_runner_timeout
        )
        fail(f"task runner timed out after {cfg.task_runner_timeout}s")
    except Exception as exc:  # noqa: BLE001
        log.exception("task launcher crashed for job %s", job.id)
        fail(f"{type(exc).__name__}: task launch crashed (see server log)")

    # Reached for docker (success or failure) and for any launch failure — but
    # NOT the kubernetes success path (which returned above). Finalize once.
    _finalize_task(job.id)
    _untrack_pod_task(job.id)


def _launch_review_pod(
    job: Job, worker_cfg: Config, req: ReviewRequest, token: str
) -> None:
    """Out-of-process launcher for a UI PR review (REVIEW_EXECUTION != inprocess,
    SERGE_ORCHESTRATOR_PODS_PLAN.md Phase 3). Mirrors :func:`_launch_task_pod`:
    kubernetes is non-blocking (the watcher/callback reconcile), docker blocks.
    The pod runs ``prepare_review`` and streams the draft back over the callback;
    publish still happens in serge on the human's approval. ``token`` is the
    installation token serge already minted for this repo."""

    def emit(kind: str, text: str) -> None:
        _push_event(job, kind, text)

    def fail(message: str) -> None:
        job.status = "error"
        job.error = message
        emit("step", "error")
        emit("error", message)
        emit("done", "")

    task = _PodTask(
        job=job,
        worker_cfg=worker_cfg,
        req=req,  # a ReviewRequest here; _finalize only needs it for notify
        backend=cfg.review_execution,
        deadline=time.monotonic() + (cfg.task_runner_timeout or 3600) + 60,
    )
    with _pod_tasks_lock:
        _pod_tasks[job.id] = task

    image = cfg.review_runner_image or cfg.task_runner_image
    try:
        if cfg.review_execution not in ("docker", "kubernetes"):
            raise TaskError(
                f"review_execution={cfg.review_execution!r} is not a launcher backend",
                status_code=501,
            )
        if not image:
            raise TaskError(
                "REVIEW_RUNNER_IMAGE / TASK_RUNNER_IMAGE is not configured",
                status_code=500,
            )
        if not cfg.task_callback_base_url:
            raise TaskError("TASK_CALLBACK_BASE_URL is not configured", status_code=500)

        callback_token = secrets.token_urlsafe(32)
        job.callback_token = callback_token
        spec = build_spec(
            job_id=job.id,
            request=dataclasses.asdict(req),
            github_token=token,
            request_type="review",
            llm={
                "api_base": worker_cfg.llm_api_base,
                "api_key": worker_cfg.llm_api_key,
                "model": worker_cfg.llm_model,
                "bill_to": worker_cfg.llm_bill_to,
                "stream": worker_cfg.llm_stream,
            },
            config=runner_config(worker_cfg),
            callback_url=(
                f"{cfg.task_callback_base_url}/internal/tasks/{job.id}/events"
            ),
            callback_token=callback_token,
            token_url=(
                f"{cfg.task_callback_base_url}/internal/tasks/{job.id}/github-token"
            ),
        )
        emit("step", "launch")
        emit("log", f"Launching review runner ({cfg.review_execution}: {image})…")

        if cfg.review_execution == "kubernetes":
            job_name, namespace = create_kubernetes(
                spec,
                K8sLaunchOptions(
                    image=image,
                    namespace=cfg.task_k8s_namespace,
                    service_account=cfg.task_k8s_service_account,
                    node_selector=parse_node_selector(cfg.task_k8s_node_selector),
                    proxy=cfg.task_runner_proxy,
                    no_proxy=cfg.task_runner_no_proxy,
                    memory=cfg.task_runner_memory,
                ),
                timeout=cfg.task_runner_timeout,
            )
            with _pod_tasks_lock:
                task.job_name = job_name
                task.namespace = namespace
            emit(
                "log",
                f"Runner pod {job_name} created; waiting for it to schedule + "
                "pull the image (can take ~1–2 min on a cold node)…",
            )
            return  # watcher + callback own the rest

        code, _out = launch_docker(
            spec,
            DockerLaunchOptions(
                image=image,
                network=cfg.task_runner_network,
                proxy=cfg.task_runner_proxy,
                memory=cfg.task_runner_memory,
                name=f"serge-review-{job.id[:12]}",
            ),
            wait=True,
            timeout=cfg.task_runner_timeout,
        )
        if job.status == "running":
            log.warning(
                "review %s runner exited (code=%s) with no terminal callback",
                job.id,
                code,
            )
            fail(f"review runner exited without reporting (exit code {code})")
    except (TaskError, AppNotInstalledError, K8sSandboxError) as exc:
        log.warning("review %s launch failed: %s", job.id, exc)
        fail(str(exc))
    except subprocess.TimeoutExpired:
        log.warning("review %s runner timed out", job.id)
        fail(f"review runner timed out after {cfg.task_runner_timeout}s")
    except Exception as exc:  # noqa: BLE001
        log.exception("review launcher crashed for job %s", job.id)
        fail(f"{type(exc).__name__}: review launch crashed (see server log)")

    _finalize_task(job.id)
    _untrack_pod_task(job.id)


def _webhook_publish_or_report(job: Job) -> None:
    """serge-side GitHub write for a **webhook** review whose pod just reported
    (SERGE_ORCHESTRATOR_PODS_PLAN.md Phase 4). Runs in a thread off the callback:
    on success it auto-publishes the draft (no human in the loop); on error it
    posts the failure comment. Kept in serge — a GitHub API call, not LLM work —
    so the pod stays a pure LLM worker and the error/publish logic isn't
    duplicated. Best-effort: a failure here is logged, never re-raised."""
    task = _pod_tasks.get(job.id)
    worker_cfg = task.worker_cfg if task else cfg
    req = task.req if task else None
    if not (cfg.github_app_id and cfg.github_private_key):
        return
    try:
        iid = installation_id_for_repo(
            cfg.github_app_id, cfg.github_private_key, job.target_owner, job.target_repo
        )
        token = installation_token(cfg.github_app_id, cfg.github_private_key, iid)
        gh = GitHubClient(token)
    except Exception as exc:  # noqa: BLE001
        log.warning("webhook publish: token mint failed for %s", job.id, exc_info=True)
        # No token, so no comment either; but the job must not look done.
        if job.status != "error" and job.draft is not None:
            job.status = "error"
            job.error = (
                f"review ready but not published: GitHub token mint failed "
                f"({type(exc).__name__}); publish it from the review page"
            )
        return

    if job.status == "error":
        if isinstance(req, ReviewRequest):
            _post_webhook_failure_comment(
                gh, req, job.error or "review failed", raw_output=job.raw_llm_output
            )
        return
    if job.draft is not None:
        try:
            # Webhook reviews are advisory and must not block the PR.
            job.published_draft = publish_review(
                worker_cfg, gh, job.draft, edits=ReviewEdits(event="COMMENT")
            )
            job.status = "published"
        except EmptyReviewError as exc:
            # Nothing publishable came out of the model. Record it as an error
            # and tell the human who triggered the review, instead of leaving
            # the job looking done with no review on the PR.
            log.warning("webhook auto-publish: %s", exc)
            job.status = "error"
            job.error = str(exc)
            if isinstance(req, ReviewRequest):
                _post_webhook_failure_comment(gh, req, exc.user_message())
        except Exception as exc:  # noqa: BLE001
            # The draft is fine and can still be published from the UI; what
            # must not happen is a job that looks done with nothing on the PR
            # and nothing in the thread (transformers#51247, 2026-11-25: the
            # trigger author waited six hours, then gave up).
            log.exception("webhook auto-publish failed for job %s", job.id)
            job.status = "error"
            job.error = (
                f"review ready but publishing to GitHub failed "
                f"({type(exc).__name__}); publish it from the review page"
            )
            _post_publish_failure_comment(gh, job, req)


def _review_page_url(job: Job) -> Optional[str]:
    """Absolute URL of the job's review page, from the OAuth callback's origin
    (the one public URL serge is configured with). None when it is unset."""
    base = cfg.github_oauth_callback_url or ""
    parts = urllib.parse.urlsplit(base)
    if not (parts.scheme and parts.netloc):
        return None
    return (
        f"{parts.scheme}://{parts.netloc}/reviews/{job.target_owner}/"
        f"{job.target_repo}/{job.target_number}/{job.id}"
    )


def _post_publish_failure_comment(
    gh: GitHubClient, job: Job, req: Optional[ReviewRequest]
) -> None:
    """Tell the PR thread a finished review could not be posted. Works without
    the in-memory request too (a serge restart between launch and callback
    drops ``_pod_tasks``): the job row carries the target."""
    url = _review_page_url(job)
    message = job.error or "review ready but publishing to GitHub failed"
    if url:
        message += f": {url}"
    if isinstance(req, ReviewRequest):
        _post_webhook_failure_comment(gh, req, message)
        return
    try:
        gh.post_issue_comment(
            job.target_owner,
            job.target_repo,
            job.target_number,
            f"⚠️ Serge review failed: {message}",
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("failed to post publish-failure comment for %s: %s", job.id, exc)


def _notify_task_finished(worker_cfg: Config, req: TaskRequest, job: Job) -> None:
    if not req.slack_notify_task_finished:
        return
    result = job.task_result or {}
    try:
        pr_number = result.get("pr_number") or req.pr_number
        post_task_finished_notification(
            token=worker_cfg.slack_bot_token,
            channel=req.slack_channel or worker_cfg.slack_report_channel,
            repo_full_name=req.repo_full_name,
            status=job.status,
            message=result.get("message") or job.error or "",
            pr_number=pr_number,
            pr_url=result.get("url"),
            job_id=job.id,
            error=job.error,
        )
    except Exception:
        log.debug("failed to notify Slack for finished task %s", job.id, exc_info=True)


def _bool_env_safe(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# FastAPI app + routes.
# ---------------------------------------------------------------------------
app = FastAPI(title="Serge web reviewer")
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.middleware("http")
async def _stamp_build(request: Request, call_next):
    """Stamp the running build onto every response.

    Two ways, so it is visible no matter how a client consumes the API:
    - ``X-Serge-Version`` / ``X-Serge-Commit`` headers on *all* responses
      (HTML pages, redirects, SSE streams included).
    - a ``serge`` field merged into every JSON object body, so callers that
      only read the payload (the GitHub Action, curl, the web UI) see which
      commit answered them. Lists and streams are left untouched.
    """
    response = await call_next(request)
    sha = git_sha()
    response.headers["X-Serge-Version"] = __version__
    if sha:
        response.headers["X-Serge-Commit"] = sha
    ctype = response.headers.get("content-type", "")
    # Only rewrite buffered JSON; never drain an SSE/streaming body.
    if not ctype.startswith("application/json") or isinstance(
        response, StreamingResponse
    ):
        return response
    body = b"".join([chunk async for chunk in response.body_iterator])
    try:
        data = _json.loads(body)
    except (ValueError, UnicodeDecodeError):
        data = None
    if isinstance(data, dict) and "serge" not in data:
        data["serge"] = {"version": __version__, "commit": sha}
        body = _json.dumps(data).encode("utf-8")
    headers = dict(response.headers)
    headers.pop("content-length", None)  # recomputed from the new body
    return Response(
        content=body,
        status_code=response.status_code,
        headers=headers,
        media_type="application/json",
    )


@app.on_event("startup")
async def _start_clone_cache_gc() -> None:
    """Hourly GC of the clone cache: drop bare repos untouched for longer
    than the TTL. Runs in a thread so it never blocks the event loop."""
    ttl = cfg.web_clone_cache_ttl_seconds

    async def _loop() -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                await asyncio.to_thread(_clone_cache.gc, ttl)
            except Exception:  # noqa: BLE001
                log.exception("clone cache GC failed")

    asyncio.create_task(_loop())


@app.on_event("startup")
async def _start_pod_job_watcher() -> None:
    """Reconcile non-blocking kubernetes task pods: detect a Job that finished
    without a terminal callback (crash / OOM / eviction) and mark it errored,
    and reap finished Jobs (SERGE_ORCHESTRATOR_PODS_PLAN.md Phase 1). A no-op for
    docker/inprocess deployments (no kubernetes pod tasks are tracked), so it
    never touches the kubernetes client unless a k8s task exists."""

    async def _loop() -> None:
        while True:
            await asyncio.sleep(_POD_WATCH_INTERVAL)
            with _pod_tasks_lock:
                tasks = [t for t in _pod_tasks.values() if t.backend == "kubernetes"]
            for task in tasks:
                try:
                    await asyncio.to_thread(_reconcile_pod_task, task)
                except Exception:  # noqa: BLE001
                    log.exception("pod job watcher failed for %s", task.job.id)

    asyncio.create_task(_loop())


@app.on_event("startup")
async def _sync_egress_allowlist_on_start() -> None:
    """Reconcile the serge-egress allowlist with the built-in + configured LLM
    provider hosts at boot, so pod-based reviews reach any provider an admin has
    set up. A no-op off the kubernetes backend (serge runs without kube)."""
    _spawn_egress_sync()


@app.middleware("http")
async def _no_cache_static(request: Request, call_next):
    """Force browsers to revalidate /static/* on every load. Saves
    users from staring at a stale review.js after we push fixes."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def _lookup_pr_head_ref(
    installation_id: int, owner: str, repo: str, number: int
) -> Optional[str]:
    """Best-effort head branch of a PR, via an installation token. Returns None
    on any error — the caller then treats the comment as a normal review."""
    try:
        assert cfg.github_app_id and cfg.github_private_key
        token = installation_token(
            cfg.github_app_id, cfg.github_private_key, installation_id
        )
        pr = GitHubClient(token).get_pr(owner, repo, number)
        return (pr.get("head") or {}).get("ref") or None
    except Exception:  # noqa: BLE001
        log.warning(
            "could not resolve head ref for %s/%s#%d; treating comment as a review",
            owner,
            repo,
            number,
            exc_info=True,
        )
        return None


def _ack_comment_reaction(
    installation_id: int, owner: str, repo: str, comment_id: Optional[int]
) -> None:
    """React 👀 to the trigger comment so the maintainer sees serge took the
    request — the task runs for minutes and the commit is the only other signal.
    Best-effort; a failed reaction never blocks the dispatch."""
    if not comment_id:
        return
    try:
        assert cfg.github_app_id and cfg.github_private_key
        token = installation_token(
            cfg.github_app_id, cfg.github_private_key, installation_id
        )
        GitHubClient(token).add_reaction_to_issue_comment(
            owner, repo, comment_id, "eyes"
        )
    except Exception:  # noqa: BLE001
        log.warning(
            "could not react to trigger comment %s on %s/%s",
            comment_id,
            owner,
            repo,
            exc_info=True,
        )


def _is_comment_revision_job(job: Job) -> bool:
    """True for a task dispatched from a PR comment (not the OIDC /tasks flow,
    which reports to its GitHub Actions caller, and not a review)."""
    return (
        job.kind == "task"
        and job.source == "webhook"
        and (job.task_spec or {}).get("source") == "comment"
    )


def _comment_revision_reply_prefix(req: TaskRequest, job: Job) -> str:
    """A quote-reply header pointing at the original ask. GitHub issue comments
    (which the ``@mention`` trigger is) do not thread, so the outcome reads as a
    reply by mentioning the asker, linking their comment, and quoting it."""
    spec = job.task_spec or {}
    commenter = spec.get("actor") or job.user
    comment_id = spec.get("comment_id")
    link = (
        f"https://github.com/{req.owner}/{req.repo}/pull/{req.pr_number}"
        f"#issuecomment-{comment_id}"
    )
    head = f"@{commenter} " if commenter else ""
    head += f"on [your request]({link}):" if comment_id else "on your request:"
    quote = ""
    if req.instruction:
        first = req.instruction.strip().splitlines()[0]
        quote = f"\n\n> {first}"
    return f"{head}{quote}\n\n"


def _post_comment_revision_outcome(req: TaskRequest, job: Job) -> None:
    """Report a comment-triggered revision's outcome as a reply to the original
    ask, so the maintainer who asked gets closure instead of a silent task.
    No-op for any other task. Best-effort — a failed post never affects the
    task result."""
    if not _is_comment_revision_job(job) or not req.pr_number:
        return
    status = job.status
    if status == "published":
        body = ":white_check_mark: Pushed a revision to this PR."
    elif status == "no_fix":
        body = (
            ":information_source: I looked at this but did not change the patch "
            "(no safe edit found). Re-phrase the request and mention me again if "
            "that is not what you expected."
        )
    elif status == "error":
        reason = job.error or "the task failed; see the serge logs."
        body = f":warning: I could not revise the patch: {reason}"
    else:
        # awaiting_approval and any non-terminal state: nothing to say here.
        return
    body = _comment_revision_reply_prefix(req, job) + body
    try:
        assert cfg.github_app_id and cfg.github_private_key
        installation_id = installation_id_for_repo(
            cfg.github_app_id, cfg.github_private_key, req.owner, req.repo
        )
        token = installation_token(
            cfg.github_app_id, cfg.github_private_key, installation_id
        )
        GitHubClient(token).post_issue_comment(req.owner, req.repo, req.pr_number, body)
    except Exception:  # noqa: BLE001
        log.warning(
            "could not post comment-revision outcome to %s/%s#%d",
            req.owner,
            req.repo,
            req.pr_number,
            exc_info=True,
        )


async def _dispatch_comment_revision(
    req: ReviewRequest, installation_id: int
) -> Optional[Response]:
    """Run the write-capable task flow (``existing_pr``) from a maintainer's
    comment on a serge-owned fix PR: the comment after the mention is the
    instruction, and serge pushes a revised patch onto the PR branch.

    Returns a Response when it takes over, or None to let the caller fall back to
    the normal read-only review path — for a bare mention (a review request, not
    a revision), a repo not opted into the write flow, or a malformed request.
    The ``existing_pr`` ownership guard and ``task_max_followups`` cap still
    apply inside the task runner; this only routes the request."""
    instruction = strip_trigger_mention(req.trigger_comment_body, cfg.mention_trigger)
    if not instruction:
        return None
    try:
        worker_cfg, provider, llm_api_base, llm_model = _resolve_task_worker_cfg(
            req.owner, req.repo
        )
    except HTTPException:
        log.info(
            "comment revision for %s/%s#%d requested but the write flow is not "
            "enabled for the repo; posting a review instead",
            req.owner,
            req.repo,
            req.number,
        )
        return None
    try:
        task_req = build_task_request(
            {
                "instruction": instruction,
                "context": (
                    f"{req.commenter} asked for this change in a comment on "
                    f"serge's pull request #{req.number}. Revise the existing "
                    "patch accordingly."
                ),
                "output": {"mode": "existing_pr", "pr_number": req.number},
            },
            owner=req.owner,
            repo=req.repo,
        )
    except TaskError:
        log.warning(
            "could not build comment-revision task for %s/%s#%d",
            req.owner,
            req.repo,
            req.number,
            exc_info=True,
        )
        return None
    # A maintainer's revision has no failure group; the GPU verify gate would
    # find no test node-ids and revert the commit it was asked to make.
    task_req.gpu_verify = False

    spec_summary = {
        "mode": task_req.mode,
        "base_ref": task_req.base_ref,
        "pr_number": task_req.pr_number,
        "branch_prefix": task_req.branch_prefix,
        "instruction": task_req.instruction[:1000],
        "context_chars": len(task_req.context),
        "actor": req.commenter,
        "source": "comment",
        # Lets the terminal outcome reply to the original ask (mention + link).
        "comment_id": req.trigger_comment_id,
    }
    job = Job(
        id=uuid.uuid4().hex,
        user=req.commenter,
        target_owner=req.owner,
        target_repo=req.repo,
        target_number=req.number,
        trigger_comment=_stored_instruction(task_req.instruction),
        llm_provider=provider,
        llm_api_base=llm_api_base,
        llm_model=llm_model,
        created_at=time.time(),
        llm_api_key=worker_cfg.llm_api_key,
        source="webhook",
        kind="task",
        task_spec=spec_summary,
    )
    _enable_job_billing(
        job, _store.find_provider_config_for_repo(owner=req.owner, repo=req.repo)
    )
    worker_cfg = dataclasses.replace(
        worker_cfg, llm_billing_session_id=_billing_session_id(job)
    )
    job.loop = asyncio.get_running_loop()
    with _jobs_lock:
        _jobs[job.id] = job
    _store.insert_job(
        id=job.id,
        user=job.user,
        target_owner=job.target_owner,
        target_repo=job.target_repo,
        target_number=job.target_number,
        trigger_comment=job.trigger_comment,
        llm_provider=job.llm_provider,
        llm_api_base=job.llm_api_base,
        llm_model=job.llm_model,
        created_at=job.created_at,
        status=job.status,
        source="webhook",
        kind="task",
        task_spec_json=_json.dumps(spec_summary),
    )
    _prune_store()
    worker = _run_task_worker if cfg.task_execution == "inprocess" else _launch_task_pod
    _TASK_POOL.submit(worker, job, worker_cfg, task_req)
    await asyncio.to_thread(
        _ack_comment_reaction,
        installation_id,
        req.owner,
        req.repo,
        req.trigger_comment_id,
    )
    log.info(
        "queued comment-revision task %s for %s/%s#%d by %s using %s model=%s",
        job.id,
        req.owner,
        req.repo,
        req.number,
        req.commenter,
        provider,
        llm_model or "<auto>",
    )
    return JSONResponse(
        status_code=202,
        content={
            "id": job.id,
            "repo": f"{req.owner}/{req.repo}",
            "mode": task_req.mode,
            "kind": "task",
            "url": f"/tasks/{req.owner}/{req.repo}/{job.id}",
        },
    )


@app.post("/webhook")
async def github_app_webhook(request: Request) -> Response:
    body = await request.body()
    if not cfg.github_webhook_secret:
        log.error("rejected GitHub webhook: GITHUB_WEBHOOK_SECRET is not configured")
        raise HTTPException(status_code=503, detail="webhook_not_configured")
    sig = request.headers.get("X-Hub-Signature-256", "")
    if not _verify_webhook_signature(body, sig):
        log.warning("rejected GitHub webhook with bad signature")
        raise HTTPException(status_code=401, detail="bad_signature")

    event = request.headers.get("X-GitHub-Event", "")
    try:
        payload = _json.loads(body.decode("utf-8") or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="bad_json") from exc

    if event == "ping":
        return JSONResponse({"pong": True})

    req = build_review_request(event, payload, cfg.mention_trigger)
    if req is None:
        return Response(status_code=204)

    installation = payload.get("installation") or {}
    installation_id = installation.get("id")
    if not isinstance(installation_id, int):
        return Response(status_code=204)

    # A trigger comment on serge's own fix PR steers the patch (write-capable
    # task flow, existing_pr mode) rather than posting a read-only review. Only
    # plain PR comments on a serge-owned head branch qualify; inline review-
    # comment threads and human PRs fall through to the review path below.
    if (
        cfg.task_comment_revision
        and cfg.task_api_enabled
        and event == "issue_comment"
        and req.inline is None
    ):
        head_ref = await asyncio.to_thread(
            _lookup_pr_head_ref, installation_id, req.owner, req.repo, req.number
        )
        if head_ref and head_ref.startswith(SERGE_BRANCH_NAMESPACE):
            handled = await _dispatch_comment_revision(req, installation_id)
            if handled is not None:
                return handled

    resolved = _resolve_webhook_worker_cfg(req)
    if resolved is None:
        log.error(
            "webhook review for %s/%s#%d skipped: no LLM API key "
            "(no matching provider_config and LLM_API_KEY is unset)",
            req.owner,
            req.repo,
            req.number,
        )
        return JSONResponse({"status": "skipped_no_key"}, status_code=202)
    worker_cfg, provider, llm_api_base, llm_model = resolved

    # Register a persisted job so the review shows up in the journal and
    # gets a live review page (same as UI-submitted reviews). The
    # triggering commenter is recorded as the "user" for the journal; the
    # "webhook" source lets any authenticated viewer follow it.
    job = Job(
        id=uuid.uuid4().hex,
        user=req.commenter,
        target_owner=req.owner,
        target_repo=req.repo,
        target_number=req.number,
        trigger_comment=req.trigger_comment_body,
        llm_provider=provider,
        llm_api_base=llm_api_base,
        llm_model=llm_model,
        created_at=time.time(),
        llm_api_key=worker_cfg.llm_api_key,
        source="webhook",
    )
    _enable_job_billing(
        job, _store.find_provider_config_for_repo(owner=req.owner, repo=req.repo)
    )
    worker_cfg = dataclasses.replace(
        worker_cfg, llm_billing_session_id=_billing_session_id(job)
    )
    job.loop = asyncio.get_running_loop()
    with _jobs_lock:
        _jobs[job.id] = job
    _store.insert_job(
        id=job.id,
        user=job.user,
        target_owner=job.target_owner,
        target_repo=job.target_repo,
        target_number=job.target_number,
        trigger_comment=job.trigger_comment,
        llm_provider=job.llm_provider,
        llm_api_base=job.llm_api_base,
        llm_model=job.llm_model,
        created_at=job.created_at,
        status=job.status,
        source=job.source,
        task_spec_json=_json.dumps(job.task_spec),
    )
    _prune_store()
    _WEBHOOK_REVIEW_POOL.submit(
        _run_webhook_review_worker, job, worker_cfg, installation_id, req
    )
    log.info(
        "queued webhook job %s for %s/%s#%d (triggered by %s) using %s model=%s",
        job.id,
        req.owner,
        req.repo,
        req.number,
        req.commenter,
        provider,
        llm_model or "<auto>",
    )
    return JSONResponse(
        {
            "status": "accepted",
            "id": job.id,
            "url": (f"/reviews/{req.owner}/{req.repo}/{req.number}/{job.id}"),
        },
        status_code=202,
    )


def _require_user(request: Request) -> str:
    user = _current_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="not_authenticated"
        )
    return user


def _require_same_origin(request: Request) -> None:
    """CSRF guard for state-changing endpoints. SameSite=Lax already
    blocks most cross-site form posts, but Origin/Referer is the
    backstop — we refuse the request unless one of them points back at
    the host we're serving on."""
    expected_host = (request.url.netloc or "").lower()
    if not expected_host:
        return
    origin = (request.headers.get("origin") or "").strip()
    referer = (request.headers.get("referer") or "").strip()
    for header in (origin, referer):
        if not header:
            continue
        try:
            host = urllib.parse.urlparse(header).netloc.lower()
        except ValueError:
            continue
        if host == expected_host:
            return
    raise HTTPException(status_code=403, detail="bad_origin")


def _static_html(name: str) -> str:
    path = os.path.join(_STATIC_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        html = f.read()
    if name.endswith(".html"):
        html = html.replace("<!-- POWERED_BY -->", _powered_by_html())
    return html


def _serve_static(name: str) -> HTMLResponse:
    html = _static_html(name)
    return HTMLResponse(html)


def _journal_entry_url(row: dict[str, Any]) -> str:
    kind = row.get("kind") or "review"
    owner = row["target_owner"]
    repo = row["target_repo"]
    if kind == "task":
        return f"/tasks/{owner}/{repo}/{row['id']}"
    return f"/reviews/{owner}/{repo}/{row['target_number']}/{row['id']}"


def _journal_type(row: dict[str, Any]) -> str:
    if (row.get("kind") or "review") == "task":
        return "task"
    if row.get("source") == "webhook":
        return "webhook"
    return "webapp"


def _journal_tokens(n: Any) -> str:
    if not isinstance(n, int) or n <= 0:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def _journal_rows_html(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return '<tr><td colspan="9" class="hint">No calls yet.</td></tr>'
    rendered: list[str] = []
    for row in rows:
        created = row.get("created_at")
        try:
            created_ts = float(created)
        except (TypeError, ValueError):
            created_ts = 0.0
        when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(created_ts))
        entry_type = _journal_type(row)
        status_text = str(row.get("status") or "unknown")
        status_class = re.sub(r"[^a-zA-Z0-9_-]+", "-", status_text)
        # Shorten the "huggingface" org to "hf" in the label only (the link
        # href is unaffected) so the PR-or-Task column stays narrow. Mirrors
        # static/journal.js, which renders the same cell on the client refresh.
        owner_label = (
            "hf" if row["target_owner"] == "huggingface" else row["target_owner"]
        )
        target = (
            f"{owner_label}/{row['target_repo']}"
            if (row.get("kind") or "review") == "task"
            else f"{owner_label}/{row['target_repo']}#{row['target_number']}"
        )
        rendered.append(
            "<tr>"
            f'<td class="ago" title="{_html.escape(when, quote=True)}">'
            f"{_html.escape(when)}</td>"
            "<td>"
            f'<span class="source-tag type-{_html.escape(entry_type, quote=True)}">'
            f"{_html.escape(entry_type)}</span>"
            "</td>"
            f"<td>{_html.escape(str(row.get('user') or '—'))}</td>"
            "<td>"
            f'<a href="{_html.escape(_journal_entry_url(row), quote=True)}">'
            f"{_html.escape(target)}</a>"
            "</td>"
            f"<td>{_html.escape(str(row.get('llm_provider') or '—'))}</td>"
            f"<td>{_html.escape(str(row.get('llm_model') or '—'))}</td>"
            f"<td>{_html.escape(_journal_tokens(row.get('prompt_tokens')))}</td>"
            f"<td>{_html.escape(_journal_tokens(row.get('completion_tokens')))}</td>"
            "<td>"
            f'<span class="status-badge {_html.escape(status_class, quote=True)}">'
            f"{_html.escape(status_text)}</span>"
            "</td>"
            "</tr>"
        )
    return "\n".join(rendered)


def _powered_by_html() -> str:
    """Render the fixed Inference Providers badge next to the Serge brand,
    followed by the running build's version/commit so any page reveals
    which deployment is live."""
    url = "https://huggingface.co/docs/inference-providers/en/index"
    return (
        '<span class="powered-by">powered by '
        f'<a href="{_html.escape(url, quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">'
        "HF Inference Providers</a></span>" + _build_badge_html()
    )


def _build_badge_html() -> str:
    """A small ``v0.1.0 · <sha>`` badge identifying the running build."""
    sha = git_sha()
    label = f"v{__version__}"
    if sha:
        label += f" · {sha}"
    return (
        '<span class="build-badge" title="Serge build version and commit">'
        f"{_html.escape(label)}</span>"
    )


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}  # the `serge` build stamp is added by middleware


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus exposition of the finished jobs the store still holds.

    Unauthenticated, like ``/healthz``: it is scraped in-cluster over the pod
    port, and it carries no review content — job ids, repo/PR numbers, the model
    name, and counters. Deliberately a rolling window (``WEB_JOB_RETENTION``
    jobs); Prometheus is the durable side, so read history with a range query,
    not by curling this. See :mod:`reviewbot.metrics`."""
    try:
        sessions = _store.list_sessions(limit=max(cfg.web_job_retention, 1))
    except Exception:  # noqa: BLE001 — a scrape must never take the app down
        log.exception("failed to read job sessions for /metrics")
        sessions = []
    body = render_job_metrics(
        sessions,
        retention=cfg.web_job_retention,
        version=__version__,
        commit=git_sha(),
    )
    # version=0.0.4 is what Prometheus' text parser expects; without it some
    # scrapers fall back to sniffing and reject the body.
    return Response(
        content=body,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/version")
def version() -> dict:
    """The running build's version and commit SHA. Handy for confirming a
    deployment is actually serving the commit you think it is."""
    return build_info()


@app.get("/")
def index(request: Request) -> Response:
    if not _current_user(request):
        return RedirectResponse("/login", status_code=302)
    return _serve_static("index.html")


@app.get("/journal")
def journal_page(request: Request) -> Response:
    if not _current_user(request):
        return RedirectResponse("/login", status_code=302)
    rows = _store.list_all_calls(limit=cfg.web_job_retention)
    html = _static_html("journal.html")
    count = f"({len(rows)})" if rows else ""
    html = html.replace(
        '<span class="hint" id="journal-count"></span>',
        f'<span class="hint" id="journal-count">{_html.escape(count)}</span>',
    )
    html = html.replace(
        '<tbody id="journal-tbody"></tbody>',
        f'<tbody id="journal-tbody">\n{_journal_rows_html(rows)}\n</tbody>',
    )
    return HTMLResponse(html)


def _login_error(code: str) -> RedirectResponse:
    """Bounce a failed sign-in back to the login page with a machine code
    the static page turns into a human message. Beats a bare 500/JSON body
    when GitHub rejects the OAuth roundtrip."""
    return RedirectResponse(f"/login?error={code}", status_code=302)


@app.get("/login")
def login_page(request: Request) -> Response:
    if _current_user(request):
        return RedirectResponse("/", status_code=302)
    if cfg.web_dev_no_auth:
        # In dev mode there is no OAuth roundtrip; the index page is
        # immediately accessible.
        return RedirectResponse("/", status_code=302)
    return _serve_static("login.html")


@app.get("/auth/login")
def auth_login(request: Request) -> Response:
    if cfg.web_dev_no_auth:
        return RedirectResponse("/", status_code=302)
    state = secrets.token_urlsafe(24)
    sess = _load_session(request)
    sess["oauth_state"] = state
    redirect_uri = cfg.github_oauth_callback_url or str(
        request.url_for("auth_callback")
    )
    params = {
        "client_id": cfg.github_oauth_client_id or "",
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "read:org",
        "allow_signup": "false",
    }
    qs = urllib.parse.urlencode(params)
    response = RedirectResponse(
        f"https://github.com/login/oauth/authorize?{qs}", status_code=302
    )
    _save_session(response, sess)
    return response


@app.get("/auth/callback", name="auth_callback")
async def auth_callback(request: Request) -> Response:
    if cfg.web_dev_no_auth:
        return RedirectResponse("/", status_code=302)
    code = request.query_params.get("code")
    state = request.query_params.get("state")
    sess = _load_session(request)
    expected_state = sess.pop("oauth_state", None)
    if not code or not state or state != expected_state:
        return _login_error("invalid_oauth_state")

    async with httpx.AsyncClient(timeout=30) as client:
        token_resp = await client.post(
            "https://github.com/login/oauth/access_token",
            data={
                "client_id": cfg.github_oauth_client_id,
                "client_secret": cfg.github_oauth_client_secret,
                "code": code,
            },
            headers={"Accept": "application/json"},
        )
        if not token_resp.is_success:
            log.warning(
                "oauth token exchange failed: github returned %s: %s",
                token_resp.status_code,
                token_resp.text[:500],
            )
            return _login_error("github_auth_failed")
        token_body = token_resp.json()
        token = token_body.get("access_token")
        if not token:
            # GitHub answers 200 with an error payload for an expired/reused
            # code or mismatched client credentials — the token is just absent.
            log.warning(
                "oauth token exchange returned no token: %s",
                token_body.get("error_description")
                or token_body.get("error")
                or token_body,
            )
            return _login_error("github_auth_failed")

        user_resp = await client.get(
            "https://api.github.com/user",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
            },
        )
        if not user_resp.is_success:
            # A token GitHub just minted getting rejected here (typically
            # 401 "Bad credentials") points at an OAuth App credential
            # problem or a transient GitHub blip. Surface it cleanly and log
            # GitHub's own message instead of throwing an unhandled 500.
            log.warning(
                "oauth /user lookup failed: github returned %s: %s",
                user_resp.status_code,
                user_resp.text[:500],
            )
            return _login_error("github_auth_failed")
        login = user_resp.json().get("login")
        if not isinstance(login, str) or not login:
            log.warning("oauth /user succeeded but returned no login field")
            return _login_error("github_auth_failed")

        # Always fetch orgs at login: even when web_allowed_orgs is
        # empty, the provider_configs table uses orgs to gate which API
        # key a user may consume, so we need the list cached in the
        # session for later matching.
        orgs: list[str] = []
        orgs_resp = await client.get(
            "https://api.github.com/user/orgs",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
            },
        )
        if orgs_resp.is_success:
            orgs = [
                o.get("login", "")
                for o in orgs_resp.json()
                if isinstance(o, dict) and o.get("login")
            ]

    if not _user_is_allowed(login, orgs):
        # /user/orgs honors SAML SSO — if the OAuth token wasn't
        # SSO-authorized for the org, the org won't appear here even when
        # the user is a real member. Fall back to the GitHub App's own
        # view of org membership (public_members first, then the App
        # installation route) which isn't subject to user-side SSO.
        verified_via_app: list[str] = []
        if cfg.web_allowed_orgs and cfg.github_app_id and cfg.github_private_key:
            for org in cfg.web_allowed_orgs:
                if user_is_org_member(
                    cfg.github_app_id, cfg.github_private_key, org, login
                ):
                    verified_via_app.append(org)
                    break
        if not verified_via_app:
            log.warning("denied login attempt by %s (orgs=%s)", login, orgs)
            return _login_error("not_allowed")
        log.info(
            "user %s authorized via App membership lookup (orgs=%s)",
            login,
            verified_via_app,
        )

    sess["user"] = login
    sess["orgs"] = orgs
    response = RedirectResponse("/", status_code=302)
    _save_session(response, sess)
    log.info("user %s logged in (orgs=%s)", login, orgs)
    return response


@app.post("/auth/logout")
def auth_logout(request: Request) -> Response:
    _require_same_origin(request)
    response = RedirectResponse("/login", status_code=302)
    _clear_session(response)
    return response


@app.get("/reviews")
def list_reviews(request: Request) -> JSONResponse:
    """All persisted jobs the current user has submitted, newest first.
    Reads from the SQLite store so reviews survive process restarts —
    capped globally by ``web_job_retention``. For an in-flight job the
    DB row still says 'running'; we cross-reference the live registry so
    a process restart immediately reflects as 'error' even before the
    startup sweeper has run (it should already have, but belt-and-braces)."""
    user = _require_user(request)
    rows = _store.list_for_user(user, limit=cfg.web_job_retention)
    return JSONResponse(
        {
            "jobs": [
                {
                    "id": r["id"],
                    "owner": r["target_owner"],
                    "repo": r["target_repo"],
                    "number": r["target_number"],
                    "status": r["status"],
                    "kind": r.get("kind") or "review",
                    "created_at": r["created_at"],
                    "url": (
                        f"/tasks/{r['target_owner']}/{r['target_repo']}/{r['id']}"
                        if (r.get("kind") or "review") == "task"
                        else f"/reviews/{r['target_owner']}/{r['target_repo']}/"
                        f"{r['target_number']}/{r['id']}"
                    ),
                }
                for r in rows
            ]
        }
    )


@app.get("/journal/data")
def journal_data(request: Request) -> JSONResponse:
    """Cross-user activity log — every persisted review job with its
    token usage, provider/model, and status. Any authenticated user can
    read this; the allowlist already gates who has an account."""
    _require_user(request)
    rows = _store.list_all_calls(limit=cfg.web_job_retention)
    return JSONResponse(
        {
            "entries": [
                {
                    "id": r["id"],
                    "user": r["user"],
                    "owner": r["target_owner"],
                    "repo": r["target_repo"],
                    "number": r["target_number"],
                    "status": r["status"],
                    "source": r["source"],
                    "kind": r.get("kind") or "review",
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                    "provider": r["llm_provider"],
                    "model": r["llm_model"],
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "url": _journal_entry_url(r),
                }
                for r in rows
            ]
        }
    )


@app.get("/llm-options")
def llm_options(request: Request) -> JSONResponse:
    _require_user(request)
    provider = _infer_llm_provider(cfg.llm_api_base)
    custom_base = cfg.llm_api_base if provider == _LLM_PROVIDER_CUSTOM else ""

    def _provider_entry(pid: str, label: str, base_url: str) -> dict:
        entry: dict[str, Any] = {"id": pid, "label": label, "base_url": base_url}
        # The server-configured cfg.llm_model is the default for whichever
        # provider matches cfg.llm_api_base; other providers fall back to
        # the static per-provider defaults so switching in the UI lands on
        # something sensible instead of an empty box.
        default_model = (
            cfg.llm_model
            if pid == provider and cfg.llm_model
            else _LLM_PROVIDER_DEFAULT_MODELS.get(pid, "")
        )
        if default_model:
            entry["default_model"] = default_model
        return entry

    return JSONResponse(
        {
            "default_provider": provider,
            "default_model": cfg.llm_model or "",
            "custom_base_url": custom_base,
            "default_max_input_tokens": cfg.llm_max_input_tokens,
            "providers": [
                _provider_entry(
                    _LLM_PROVIDER_HF, "HF", _LLM_PROVIDER_BASES[_LLM_PROVIDER_HF]
                ),
                _provider_entry(
                    _LLM_PROVIDER_OPENAI,
                    "OpenAI",
                    _LLM_PROVIDER_BASES[_LLM_PROVIDER_OPENAI],
                ),
                _provider_entry(
                    _LLM_PROVIDER_ANTHROPIC,
                    "Anthropic",
                    _LLM_PROVIDER_BASES[_LLM_PROVIDER_ANTHROPIC],
                ),
                _provider_entry(_LLM_PROVIDER_CUSTOM, "Custom", custom_base),
            ],
        }
    )


def _tool_capable_hf_models(payload: Any) -> list[str]:
    """Extract the ids of HF Router models that can drive an agentic
    review — at least one ``live`` provider advertising ``supports_tools``.
    Serge's review loop relies on browse tools, so models that can't call
    tools would degrade silently; we keep them out of the dropdown. Sorted
    case-insensitively and de-duplicated."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []
    ids: set[str] = set()
    for entry in data:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        providers = entry.get("providers")
        if not isinstance(providers, list):
            continue
        if any(
            isinstance(p, dict)
            and p.get("status") == "live"
            and p.get("supports_tools") is True
            for p in providers
        ):
            ids.add(model_id)
    return sorted(ids, key=str.lower)


async def _fetch_hf_router_models() -> list[str]:
    """Tool-capable HF Router model ids, cached for ``_HF_MODELS_TTL_SECONDS``.
    On a fetch error the last good list (possibly empty) is returned so a
    transient router blip doesn't blank out the dropdown — the form falls
    back to a free-text box when the list is empty."""
    now = time.monotonic()
    with _hf_models_lock:
        # Use fetched_at (0.0 until the first successful fetch) rather than
        # the list's truthiness to gauge freshness — a valid fetch that
        # yields no tool-capable models is still a fetch worth caching, and
        # keying on truthiness would re-hit the router on every call.
        fetched_at = _hf_models_cache["fetched_at"]
        if fetched_at > 0 and now - fetched_at < _HF_MODELS_TTL_SECONDS:
            return _hf_models_cache["models"]
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(_HF_MODELS_URL)
        resp.raise_for_status()
        models = _tool_capable_hf_models(resp.json())
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("Failed to fetch HF router models from %s: %s", _HF_MODELS_URL, exc)
        with _hf_models_lock:
            return _hf_models_cache["models"]
    with _hf_models_lock:
        _hf_models_cache["models"] = models
        _hf_models_cache["fetched_at"] = now
    return models


@app.get("/llm-options/hf-models")
async def hf_models(request: Request) -> JSONResponse:
    """Tool-capable models served by the HF Router, for the provider
    dropdown that appears when ``hf`` is the selected provider."""
    _require_user(request)
    return JSONResponse({"models": await _fetch_hf_router_models()})


def _models_for_provider_config(matched: dict[str, Any]) -> dict[str, Any]:
    """List the models a stored provider config's endpoint advertises,
    using its key server-side. Never raises: ``{models: [...]}`` on
    success, ``{models: [], error, error_code}`` when the provider's
    ``/models`` route can't be reached — the form then keeps the
    free-text box. The cause only ever reaches the server log: the
    endpoint's own error text can carry sensitive detail."""
    body: dict[str, Any] = {"models": []}
    provider = matched["provider"]
    try:
        api_base = _api_base_for_provider(provider, custom_base=matched.get("api_base"))
        bill_to = _llm_bill_to_for_provider(provider)
        client = ChatCompletionClient(
            api_base, matched["api_key"], bill_to=bill_to, stream=False
        )
        body["models"] = client.list_models()
    except Exception as exc:  # noqa: BLE001 — a failed listing is a hint, not a 500
        log.error("could not list models for provider %s", provider, exc_info=True)
        body["error"] = "Could not retrieve list of models"
        body["error_code"] = exc.status_code if isinstance(exc, HTTPException) else 500
    return body


@app.get("/llm-options/models")
def llm_option_models(request: Request, provider: str) -> JSONResponse:
    """Model ids for the selected provider, listed with a stored key the
    user is already authorized to use — no repo required. This is what
    makes the submit form's Model field a dropdown on page load; once a
    PR is typed, ``/reviews/models`` re-lists against the config that
    actually matches that repo. HF keeps its own public catalogue
    (``/llm-options/hf-models``), which needs no key at all.

    Always HTTP 200: ``{models: [], error?, error_code?}`` when the user
    has no config for the provider or its ``/models`` route fails."""
    user = _require_user(request)
    if provider not in _VALID_PROVIDERS:
        raise HTTPException(status_code=400, detail="bad_provider")
    matched = _store.find_provider_config_for_provider(
        user=user, user_orgs=_current_user_orgs(request), provider=provider
    )
    if matched is None:
        return JSONResponse({"models": []})
    return JSONResponse(_models_for_provider_config(matched))


@app.get("/reviews/lookup-provider")
def lookup_provider(request: Request, owner: str, repo: str) -> JSONResponse:
    """Pre-flight match for the submit form: given a (owner, repo)
    pulled from the PR field as the user types, return the provider +
    default model from the best-matching ``provider_config`` so the UI
    can auto-fill its dropdown. Never returns the api_key — only the
    fields the form is allowed to display. Returns ``match: null`` when
    no config matches; the form then shows a hint that submission will
    be refused until an admin adds one."""
    user = _require_user(request)
    if not _GH_NAME_RE.match(owner) or not _GH_NAME_RE.match(repo):
        raise HTTPException(status_code=400, detail="bad_repo")
    # Build the response first so the org-augmenting helper can attach
    # a refreshed session cookie to it when new memberships are
    # discovered via the App.
    payload: dict[str, Any] = {"match": None}
    placeholder = JSONResponse(payload)
    user_orgs = _effective_user_orgs_for_repo(
        request,
        placeholder,
        user,
        owner,
        repo,
    )
    matched = _store.find_provider_config(
        user=user,
        user_orgs=user_orgs,
        owner=owner,
        repo=repo,
    )
    if matched is not None:
        payload = {
            "match": {
                "provider": matched["provider"],
                "default_model": matched.get("default_model") or "",
                "api_base": matched.get("api_base") or "",
                "repo_pattern": matched["repo_pattern"],
            }
        }
    final = JSONResponse(payload)
    # Forward the session cookie that the helper attached to the
    # placeholder so the augmented orgs persist across requests.
    cookie = placeholder.headers.get("set-cookie")
    if cookie:
        final.raw_headers.append((b"set-cookie", cookie.encode("latin-1")))
    return final


@app.get("/reviews/models")
def review_models(request: Request, owner: str, repo: str) -> JSONResponse:
    """Model ids available for the provider config that matches (owner, repo),
    for the submit form's Model dropdown. Mirrors ``lookup-provider``'s match +
    authorization exactly, then lists models with the matched config's stored
    key server-side — the key never reaches the browser. HF has its own public
    catalogue (``/llm-options/hf-models``); this covers the keyed providers,
    whose key is only knowable once the repo (hence its config) is resolved.

    Always HTTP 200: ``{models: [...]}`` on success, ``{models: [], error?,
    error_code?}`` when nothing matches or the provider's ``/models`` route
    fails — the form then keeps the free-text box."""
    user = _require_user(request)
    if not _GH_NAME_RE.match(owner) or not _GH_NAME_RE.match(repo):
        raise HTTPException(status_code=400, detail="bad_repo")
    # _effective_user_orgs_for_repo may mint a refreshed session cookie; carry
    # it onto whatever response we ultimately return, as lookup-provider does.
    placeholder = JSONResponse({"models": []})
    user_orgs = _effective_user_orgs_for_repo(request, placeholder, user, owner, repo)
    matched = _store.find_provider_config(
        user=user, user_orgs=user_orgs, owner=owner, repo=repo
    )
    if matched is None:
        return placeholder
    resp = JSONResponse(_models_for_provider_config(matched))
    cookie = placeholder.headers.get("set-cookie")
    if cookie:
        resp.raw_headers.append((b"set-cookie", cookie.encode("latin-1")))
    return resp


@app.get("/admin")
def admin_page(request: Request) -> Response:
    if not _current_user(request):
        return RedirectResponse("/login", status_code=302)
    return _serve_static("admin.html")


@app.get("/admin/pods")
def admin_pods_page(request: Request) -> Response:
    if not _current_user(request):
        return RedirectResponse("/login", status_code=302)
    return _serve_static("admin_pods.html")


def _pod_row(pod: Optional[dict], task: Optional["_PodTask"]) -> dict[str, Any]:
    """One admin-pods table row, joining the live k8s pod (if any) with serge's
    tracked task (if any). Either side may be absent: a just-launched task has no
    pod yet; an orphan pod (serge restarted) has no tracked task."""
    job = task.job if task else None
    start_epoch = None
    if pod and pod.get("start_epoch"):
        start_epoch = pod["start_epoch"]
    elif job is not None:
        start_epoch = job.created_at
    return {
        "job_id": job.id if job else "",
        "pod": (pod or {}).get("pod", ""),
        "job_name": (pod or {}).get("job_name", "") or (task.job_name if task else ""),
        "namespace": (task.namespace if task else "") or (cfg.task_k8s_namespace or ""),
        "kind": (job.kind if job else "task"),
        "repo": (f"{job.target_owner}/{job.target_repo}" if job else ""),
        "number": (job.target_number if job else 0),
        "user": (job.user if job else ""),
        "status": (job.status if job else ""),  # serge's view of the job
        "phase": (pod or {}).get("phase", ""),  # kubernetes pod phase
        "node": (pod or {}).get("node", ""),
        "backend": (task.backend if task else "kubernetes"),
        "start_epoch": start_epoch,
    }


@app.get("/admin/pods/data")
def admin_pods_data(request: Request) -> JSONResponse:
    """Live pod-backed task jobs for the admin monitor. Kubernetes: the actual
    running pods in the cluster, joined with serge's tracked tasks for repo/user
    context (so orphans left by a serge restart still show up). Docker/inprocess:
    serge's tracked tasks. Admin-only (it exposes cross-user activity + a kill
    action)."""
    user = _require_user(request)
    if not _is_admin(user):
        raise HTTPException(status_code=403, detail="admin_only")

    with _pod_tasks_lock:
        tracked = list(_pod_tasks.values())
    by_job_name = {t.job_name: t for t in tracked if t.job_name}

    rows: list[dict[str, Any]] = []
    error: Optional[str] = None
    backend = cfg.task_execution

    if backend == "kubernetes":
        try:
            _ns, pods = list_task_pods(cfg.task_k8s_namespace)
        except Exception as exc:  # noqa: BLE001 — surface, don't 500 the page
            log.warning("admin/pods: could not list task pods: %s", exc)
            error = str(exc)
            pods = []
        seen: set[str] = set()
        for pod in pods:
            rows.append(_pod_row(pod, by_job_name.get(pod["job_name"])))
            if pod["job_name"]:
                seen.add(pod["job_name"])
        # Tracked k8s tasks whose pod hasn't shown up yet (just launched).
        for task in tracked:
            if (
                task.backend == "kubernetes"
                and task.job_name
                and task.job_name not in seen
            ):
                rows.append(_pod_row(None, task))
    else:
        for task in tracked:
            rows.append(_pod_row(None, task))

    rows.sort(key=lambda r: r["start_epoch"] or 0, reverse=True)
    return JSONResponse({"pods": rows, "backend": backend, "error": error})


@app.post("/admin/pods/kill")
async def admin_pods_kill(request: Request) -> JSONResponse:
    """Delete a task Job (and its pod) by name. Admin-only + same-origin. The
    watcher/TTL would eventually reap a finished Job; this is the manual stop for
    a runaway one."""
    _require_same_origin(request)
    user = _require_user(request)
    if not _is_admin(user):
        raise HTTPException(status_code=403, detail="admin_only")
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="invalid_json_body")
    job_name = str(payload.get("job_name") or "").strip()
    namespace = str(payload.get("namespace") or "").strip() or (
        cfg.task_k8s_namespace or ""
    )
    if not job_name or not namespace:
        raise HTTPException(status_code=400, detail="job_name_and_namespace_required")
    log.info("admin %s killing task Job %s/%s", user, namespace, job_name)
    try:
        await asyncio.to_thread(cleanup_task_job, job_name, namespace)
    except Exception as exc:  # noqa: BLE001
        log.warning("admin/pods kill failed for %s: %s", job_name, exc)
        raise HTTPException(status_code=502, detail="kill_failed")
    return JSONResponse({"ok": True})


@app.get("/admin/providers")
def admin_list_providers(request: Request) -> JSONResponse:
    _require_user(request)
    rows = _store.list_provider_configs()
    return JSONResponse(
        {
            "providers": _VALID_PROVIDERS,
            "default_models": _LLM_PROVIDER_DEFAULT_MODELS,
            "configs": [_provider_config_summary(r) for r in rows],
        }
    )


@app.post("/admin/providers")
async def admin_create_provider(request: Request) -> JSONResponse:
    _require_same_origin(request)
    user = _require_user(request)
    payload = await request.json()
    fields = _parse_provider_config_payload(payload, require_api_key=True)
    config_id = uuid.uuid4().hex
    _store.insert_provider_config(
        id=config_id,
        provider=fields["provider"],
        api_key=fields["api_key"],
        api_base=fields["api_base"],
        default_model=fields["default_model"],
        repo_pattern=fields["repo_pattern"],
        allowed_users=fields["allowed_users"],
        allowed_orgs=fields["allowed_orgs"],
        task_write_enabled=fields["task_write_enabled"],
        created_by=user,
    )
    log.info(
        "user %s added provider config %s (%s for %s)",
        user,
        config_id,
        fields["provider"],
        fields["repo_pattern"],
    )
    # A new provider may introduce a new LLM host; keep the egress allowlist current.
    _spawn_egress_sync()
    row = _store.get_provider_config(config_id)
    assert row is not None
    return JSONResponse(_provider_config_summary(row), status_code=201)


@app.patch("/admin/providers/{config_id}")
async def admin_update_provider(request: Request, config_id: str) -> JSONResponse:
    _require_same_origin(request)
    user = _require_user(request)
    existing = _store.get_provider_config(config_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="config_not_found")
    payload = await request.json()
    # api_key is optional on update — when omitted, keep the stored
    # secret. When present (non-empty), replace it.
    fields = _parse_provider_config_payload(payload, require_api_key=False)
    updated = _store.update_provider_config(
        config_id,
        provider=fields["provider"],
        api_base=fields["api_base"],
        default_model=fields["default_model"],
        repo_pattern=fields["repo_pattern"],
        allowed_users=fields["allowed_users"],
        allowed_orgs=fields["allowed_orgs"],
        new_api_key=fields["api_key"],
        task_write_enabled=fields["task_write_enabled"],
    )
    if not updated:
        raise HTTPException(status_code=404, detail="config_not_found")
    log.info(
        "user %s updated provider config %s (%s for %s; key_replaced=%s)",
        user,
        config_id,
        fields["provider"],
        fields["repo_pattern"],
        fields["api_key"] is not None,
    )
    # The base URL may have changed; keep the egress allowlist current.
    _spawn_egress_sync()
    row = _store.get_provider_config(config_id)
    assert row is not None
    return JSONResponse(_provider_config_summary(row))


@app.delete("/admin/providers/{config_id}")
def admin_delete_provider(request: Request, config_id: str) -> JSONResponse:
    _require_same_origin(request)
    user = _require_user(request)
    deleted = _store.delete_provider_config(config_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="config_not_found")
    log.info("user %s deleted provider config %s", user, config_id)
    return JSONResponse({"status": "deleted"})


@app.post("/admin/providers/models")
async def admin_list_provider_models(request: Request) -> JSONResponse:
    """List the model ids a keyed provider's ``/models`` route advertises, for
    the admin form's default-model dropdown — the OpenAI/Anthropic/custom analog
    of the public HF catalogue (``/llm-options/hf-models``).

    Uses the ``api_key`` from the request body (the config being created, or an
    edit that typed a new key); when omitted, falls back to the stored key of
    the ``config_id`` being edited. Always HTTP 200 — ``ok`` is the verdict; a
    bad token or an endpoint with no ``/models`` route is an expected outcome
    the form shows as a hint before falling back to the free-text box, not a
    server error."""
    _require_same_origin(request)
    user = _require_user(request)
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="invalid_json_body")
    provider = (payload.get("provider") or "").strip().lower()
    if provider not in _VALID_PROVIDERS:
        raise HTTPException(status_code=400, detail="bad_provider")
    api_key = (payload.get("api_key") or "").strip()
    if not api_key:
        # No key typed — reuse the stored key of the config being edited.
        config_id = (payload.get("config_id") or "").strip()
        if config_id:
            row = _store.get_provider_config(config_id)
            if row is None:
                raise HTTPException(status_code=404, detail="config_not_found")
            api_key = row["api_key"]
    if not api_key:
        raise HTTPException(status_code=400, detail="api_key_required")
    api_base = _api_base_for_provider(
        provider, custom_base=(payload.get("api_base") or "").strip() or None
    )
    bill_to = _llm_bill_to_for_provider(provider)
    client = ChatCompletionClient(api_base, api_key, bill_to=bill_to, stream=False)
    log.info("user %s listing models for provider %s", user, provider)
    try:
        models = await asyncio.to_thread(client.list_models)
    except Exception as exc:  # noqa: BLE001 — surface the provider's own message
        return JSONResponse(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "models": []}
        )
    return JSONResponse({"ok": True, "models": models})


@app.post("/admin/providers/{config_id}/test")
def admin_test_provider(request: Request, config_id: str) -> JSONResponse:
    """Exercise a saved provider config end-to-end so an admin can confirm the
    token actually works *before* a review fails on it.

    Resolves the endpoint/model/billing exactly as a real review would, then
    makes one tiny chat-completion with the stored key (and, for HF, the
    ``X-HF-Bill-To`` org header). A ``/models`` GET is not enough: the common
    failure is a token that lists models fine but lacks permission to *call*
    Inference Providers on behalf of the org — that only shows on a real
    completion. Returns ``{ok: true, model}`` on success, or ``{ok: false,
    error}`` carrying the provider's own message (e.g. the 403 "insufficient
    permissions … on behalf of org …") so the fix is obvious. Always HTTP 200
    — ``ok`` is the verdict; a bad token is an expected result, not a server
    error."""
    _require_same_origin(request)
    user = _require_user(request)
    row = _store.get_provider_config(config_id)
    if row is None:
        raise HTTPException(status_code=404, detail="config_not_found")
    provider = row["provider"]
    api_base = _api_base_for_provider(provider, custom_base=row.get("api_base"))
    model = (
        (row.get("default_model") or "").strip()
        or _LLM_PROVIDER_DEFAULT_MODELS.get(provider)
        or None
    )
    bill_to = _llm_bill_to_for_provider(provider)
    client = ChatCompletionClient(
        api_base, row["api_key"], model=model, bill_to=bill_to, stream=False
    )
    log.info("user %s testing provider config %s (%s)", user, config_id, provider)
    try:
        # max_tokens=1: we only need the request to be *accepted*; the auth/
        # permission failure (401/403) fires before any tokens are generated.
        client.complete(
            [{"role": "user", "content": "ping"}], max_tokens=1, temperature=0.0
        )
    except LLMResponseError as exc:
        return JSONResponse({"ok": False, "error": _format_llm_error(exc)})
    except Exception as exc:  # noqa: BLE001 — surface any dial/timeout/discovery failure
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    resolved = client.model or model or ""
    message = "Token is valid and can run inference"
    if bill_to:
        message += f" (billed to {bill_to})"
    return JSONResponse({"ok": True, "model": resolved, "message": message + "."})


# --- debug-only task cap -----------------------------------------------------
# TASK_DEBUG_MAX_TASKS caps how many /tasks requests serge actually runs per
# burst, so a *manual* retrigger of the nightly triage runs only a handful of
# tasks instead of the whole batch (shorter crash-repro cycle). Requests over
# the cap are accepted (HTTP 202) but no-op'd — no job, no runner pod. A gap of
# _TASK_DEBUG_WINDOW seconds since the last request starts a fresh budget, so
# each retriggered burst gets its own N. Unset/0 = no cap. Debug knob — not for
# main; leave it out of prod once the crash is diagnosed.
_TASK_DEBUG_WINDOW = 600.0
_task_debug_lock = threading.Lock()
_task_debug_state = {"count": 0, "last": 0.0}


def _task_debug_over_cap() -> bool:
    try:
        cap = int(os.environ.get("TASK_DEBUG_MAX_TASKS") or 0)
    except ValueError:
        cap = 0
    if cap <= 0:
        return False
    now = time.monotonic()
    with _task_debug_lock:
        if now - _task_debug_state["last"] > _TASK_DEBUG_WINDOW:
            _task_debug_state["count"] = 0
        _task_debug_state["last"] = now
        if _task_debug_state["count"] >= cap:
            return True
        _task_debug_state["count"] += 1
        return False


@app.post("/tasks")
async def submit_task(request: Request) -> JSONResponse:
    """Machine-facing, write-capable endpoint: a GitHub Actions job posts an
    instruction + context and serge opens a PR (or pushes onto a serge fix
    branch) with the fix. Authenticated via GitHub Actions OIDC and
    authorized on the token's ``repository`` claim — serge only ever acts on
    the repo named in the token."""
    if not cfg.task_api_enabled:
        raise HTTPException(status_code=404, detail="tasks_api_disabled")

    token = _bearer_token(request)
    try:
        claims = verify_token(
            token,
            issuer=cfg.task_oidc_issuer,
            audience=cfg.task_oidc_audience,
        )
    except OIDCError as exc:
        raise HTTPException(status_code=401, detail=f"oidc_verification_failed: {exc}")

    owner, repo = claims.repository.split("/", 1)
    if not _GH_NAME_RE.match(owner) or not _GH_NAME_RE.match(repo):
        raise HTTPException(status_code=400, detail="bad_repository_claim")

    if _task_debug_over_cap():
        log.warning(
            "task for %s/%s skipped by TASK_DEBUG_MAX_TASKS=%s",
            owner,
            repo,
            os.environ.get("TASK_DEBUG_MAX_TASKS"),
        )
        return JSONResponse(
            status_code=202,
            content={
                "skipped": True,
                "reason": f"TASK_DEBUG_MAX_TASKS={os.environ.get('TASK_DEBUG_MAX_TASKS')} reached",
                "repo": claims.repository,
            },
        )

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid_json_body")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="invalid_json_body")

    # If the caller names a repo, it must match the OIDC repository claim —
    # the claim is authoritative, this just catches misconfiguration.
    body_repo = (payload.get("repo") or "").strip()
    if body_repo and body_repo.lower() != claims.repository.lower():
        raise HTTPException(status_code=403, detail="repo_claim_mismatch")

    try:
        req = build_task_request(payload, owner=owner, repo=repo)
    except TaskError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))

    worker_cfg, provider, llm_api_base, llm_model = _resolve_task_worker_cfg(
        owner, repo
    )

    spec_summary = {
        "mode": req.mode,
        "base_ref": req.base_ref,
        "pr_number": req.pr_number,
        "branch_prefix": req.branch_prefix,
        "instruction": req.instruction[:1000],
        "context_chars": len(req.context),
        "actor": claims.actor,
        "workflow_ref": claims.workflow_ref,
    }

    job = Job(
        id=uuid.uuid4().hex,
        user=claims.actor or "github-actions",
        target_owner=owner,
        target_repo=repo,
        target_number=req.pr_number or 0,
        trigger_comment=_stored_instruction(req.instruction),
        llm_provider=provider,
        llm_api_base=llm_api_base,
        llm_model=llm_model,
        created_at=time.time(),
        llm_api_key=worker_cfg.llm_api_key,
        source="task",
        kind="task",
        task_spec=spec_summary,
    )
    _enable_job_billing(
        job, _store.find_provider_config_for_repo(owner=owner, repo=repo)
    )
    worker_cfg = dataclasses.replace(
        worker_cfg, llm_billing_session_id=_billing_session_id(job)
    )
    job.loop = asyncio.get_running_loop()
    with _jobs_lock:
        _jobs[job.id] = job
    _store.insert_job(
        id=job.id,
        user=job.user,
        target_owner=job.target_owner,
        target_repo=job.target_repo,
        target_number=job.target_number,
        trigger_comment=job.trigger_comment,
        llm_provider=job.llm_provider,
        llm_api_base=job.llm_api_base,
        llm_model=job.llm_model,
        created_at=job.created_at,
        status=job.status,
        source="task",
        kind="task",
        task_spec_json=_json.dumps(spec_summary),
    )
    _prune_store()
    # inprocess: run the loop in a serge thread (legacy). docker/kubernetes:
    # launch a per-task runner and stream results back via the callback
    # (SERGE_PERTASK_POD_PLAN.md). The flag makes rollout reversible.
    worker = _run_task_worker if cfg.task_execution == "inprocess" else _launch_task_pod
    _TASK_POOL.submit(worker, job, worker_cfg, req)
    log.info(
        "queued task %s for %s/%s (mode=%s pr=%s) by actor=%s using %s model=%s "
        "(execution=%s)",
        job.id,
        owner,
        repo,
        req.mode,
        req.pr_number,
        claims.actor,
        provider,
        llm_model or "<auto>",
        cfg.task_execution,
    )
    return JSONResponse(
        status_code=202,
        content={
            "id": job.id,
            "repo": claims.repository,
            "mode": req.mode,
            "url": f"/tasks/{owner}/{repo}/{job.id}",
        },
    )


def _authorize_runner_callback(job_id: str, request: Request) -> Job:
    """Shared auth for the runner's internal endpoints.

    The sole authorization is the unguessable per-job bearer token serge minted
    at launch plus a live task/review job — a finished job (token cleared) or a
    wrong token is rejected."""
    token = _bearer_token(request)
    with _jobs_lock:
        job = _jobs.get(job_id)
    if (
        job is None
        or job.kind not in ("task", "review")
        or not job.callback_token
        or not hmac.compare_digest(token, job.callback_token)
    ):
        raise HTTPException(status_code=401, detail="invalid_callback_token")
    return job


@app.post("/internal/tasks/{job_id}/github-token")
async def refresh_task_github_token(job_id: str, request: Request) -> JSONResponse:
    """Mint a replacement GitHub installation token for a running runner.

    Installation tokens expire after an hour. The runner pod deliberately holds
    no App private key (serge mints the token and hands it over in the spec), so
    when a long run's token dies mid-flight the pod cannot re-mint on its own —
    it asks here, over the same authenticated channel it already streams events
    on. Scoped to the job's own target repo, so the token this returns is never
    broader than the one the pod started with.

    Internal only — same authorization as the events callback."""
    job = _authorize_runner_callback(job_id, request)
    if not (cfg.github_app_id and cfg.github_private_key):
        raise HTTPException(status_code=500, detail="github_app_not_configured")
    try:
        token = await asyncio.to_thread(
            installation_token_for_repo,
            cfg.github_app_id,
            cfg.github_private_key,
            job.target_owner,
            job.target_repo,
        )
    except AppNotInstalledError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception:  # noqa: BLE001
        log.exception("could not re-mint an installation token for job %s", job_id)
        raise HTTPException(status_code=502, detail="token_mint_failed")
    log.info(
        "re-minted the installation token for job %s (%s/%s)",
        job_id,
        job.target_owner,
        job.target_repo,
    )
    return JSONResponse({"token": token})


@app.post("/internal/tasks/{job_id}/events")
async def ingest_task_event(job_id: str, request: Request) -> JSONResponse:
    """Callback sink for the per-task runner (docker/kubernetes backends).

    The runner POSTs each streaming event and one terminal outcome here (see
    ``task_runner.CallbackEmitter``), authenticated by the unguessable per-job
    bearer token serge minted at launch. Internal only — not part of the public
    API: the sole authorization is the per-job token plus a live task job, so a
    finished job (token cleared) or a wrong token is rejected. An *event* is
    pushed onto the job's SSE stream; a *terminal* payload records the final
    ``status``/``result``/``error`` (the launcher thread then persists +
    notifies, exactly as for the in-process worker)."""
    job = _authorize_runner_callback(job_id, request)

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid_json_body")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="invalid_json_body")

    terminal = payload.get("terminal")
    if isinstance(terminal, dict):
        result = terminal.get("result")
        if job.kind == "review":
            # A review pod ships the draft (store.encode_draft) + token counts;
            # rebuild job.draft so the existing UI publish flow works unchanged.
            if isinstance(result, dict) and result.get("draft"):
                draft = decode_draft(result["draft"])
                if draft is not None:
                    draft.prompt_tokens = int(result.get("prompt_tokens") or 0)
                    draft.completion_tokens = int(result.get("completion_tokens") or 0)
                    draft.truncated_chunks = int(result.get("truncated_chunks") or 0)
                    # Only when the runner actually sent one: an older runner
                    # image omits the key, and blanking the draft's own record
                    # would persist "never ran the loop" for a review that did.
                    if result.get("session"):
                        draft.session = result["session"]
                    job.session = draft.session
                job.draft = draft
        elif isinstance(result, dict):
            job.task_result = result
            job.session = result.get("session") or {}
            try:
                _store.save_task_result(job.id, _json.dumps(result))
            except Exception:  # noqa: BLE001
                log.exception("failed to persist task result for %s", job.id)
        if isinstance(terminal.get("session"), dict) and terminal["session"]:
            # An errored runner has no ``result`` to hang counters off; it sends
            # them alongside the error instead.
            job.session = merge_session_records(job.session, terminal["session"])
        if terminal.get("error"):
            job.error = str(terminal["error"])
        if terminal.get("raw_llm_output"):
            job.raw_llm_output = str(terminal["raw_llm_output"])
        job.status = (terminal.get("status") or "error").strip() or "error"
        # Webhook reviews have no human in the loop: serge auto-publishes the
        # draft (or posts a failure comment) here, off the event loop. UI reviews
        # stop at the draft for the human to publish (unchanged).
        if job.kind == "review" and job.source == "webhook":
            await asyncio.to_thread(_webhook_publish_or_report, job)
        # Happy path: the runner reported a terminal outcome. Finalize now
        # (notify + persist) — the non-blocking launcher no longer waits to do
        # it. Idempotent: the Job watcher's later reap is a no-op. The watcher
        # still reaps the k8s Job (TTL is the backstop).
        _finalize_task(job_id)
        # Signal the live SSE stream that the job is done so the page loads the
        # draft (review) / result without a manual refresh — mirrors the final
        # "done" the in-process worker emits. The pod streams events but its
        # terminal outcome arrives as this callback, not an SSE "done".
        _push_event(job, "done", "")
    else:
        kind = str(payload.get("kind") or "log")
        text = str(payload.get("text") or "")
        _push_event(job, kind, text)
        if is_gate_broken(kind, text):
            # The image has drifted from the target repo's pins: every task
            # tonight will fail the same way. Ask for a rebuild now rather than
            # at the next scheduled refresh (serge#126). Fire and forget.
            asyncio.get_running_loop().run_in_executor(
                None, _toolchain_dispatcher.request, f"task {job_id}"
            )
    return JSONResponse({"ok": True})


# --- Dashboard API (/dashboard/*) ------------------------------------------
# GitHub writes the transformers-ci dashboard asks for (reviewbot/dashboard_api.py).
# Separate from /tasks on purpose: no LLM, no job, no runner pod, and a
# different caller (the dashboard's service token plus the acting user, who is
# checked here for write access) — /tasks and its OIDC callers are untouched.
_dashboard_roles = dashboard_api.RoleCache()


async def _dashboard_call(request: Request, operation) -> JSONResponse:
    try:
        dashboard_api.authorize_service(
            cfg.dashboard_api_token, request.headers.get("authorization") or ""
        )
        try:
            body = await request.json()
        except Exception:
            body = None
        target = dashboard_api.parse_target(body, cfg.dashboard_repositories)
        if not (cfg.github_app_id and cfg.github_private_key):
            raise dashboard_api.DashboardError(500, "github_app_not_configured")

        def run():
            token = installation_token_for_repo(
                cfg.github_app_id, cfg.github_private_key, target.owner, target.repo
            )
            return operation(GitHubClient(token), target, body)

        result = await asyncio.to_thread(run)
    except dashboard_api.DashboardError as exc:
        return JSONResponse(status_code=exc.status, content={"detail": exc.detail})
    except AppNotInstalledError as exc:
        return JSONResponse(status_code=502, content={"detail": str(exc)})
    except Exception:  # noqa: BLE001 — a GitHub failure, never a 500 trace
        log.exception("dashboard %s failed", request.url.path)
        return JSONResponse(status_code=502, content={"detail": "github_error"})
    log.info(
        "dashboard %s for %s by %s: %s",
        request.url.path,
        target.repository,
        target.actor,
        result,
    )
    return JSONResponse(result)


_dashboard_investigation_lock = threading.Lock()


def _queue_dashboard_investigation(client, target, body, loop):
    """Start an idempotent draft review; publishing remains a human action."""
    number, key = body.get("pr"), body.get("idempotency_key")
    if (
        isinstance(number, bool)
        or not isinstance(number, int)
        or not 0 < number < 10**10
    ):
        raise dashboard_api.DashboardError(400, "bad_pr")
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9.-]{8,64}", key):
        raise dashboard_api.DashboardError(400, "bad_idempotency_key")
    dashboard_api._require_write(client, target, _dashboard_roles)
    job_id = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"dashboard-investigate:{target.repository}:{target.actor}:{number}:{key}",
    ).hex
    url = f"/reviews/{target.owner}/{target.repo}/{number}/{job_id}"
    with _dashboard_investigation_lock:
        if _store.load(job_id):
            return {"id": job_id, "url": url}
        recent = _store.list_for_user(target.actor)
        if sum(row["created_at"] > time.time() - 3600 for row in recent) >= 5:
            raise dashboard_api.DashboardError(429, "rate_limited")
        if any(row["status"] == "running" for row in recent):
            raise dashboard_api.DashboardError(409, "investigation_busy")
        if client.get_pr(target.owner, target.repo, number).get("state") != "open":
            raise dashboard_api.DashboardError(409, "pr_not_open")
        req = ReviewRequest(
            owner=target.owner,
            repo=target.repo,
            number=number,
            trigger_comment_id=0,
            commenter=target.actor,
            trigger_comment_body=(
                f"{cfg.mention_trigger} Investigate this PR's CI failures. "
                "Explain the likely causes and suggest fixes, using available CI evidence. "
                "Clearly distinguish verified findings from hypotheses."
            ),
        )
        resolved = _resolve_webhook_worker_cfg(req)
        if resolved is None:
            raise dashboard_api.DashboardError(503, "no_provider_config")
        worker_cfg, provider, base, model = resolved
        job = Job(
            id=job_id,
            user=target.actor,
            target_owner=target.owner,
            target_repo=target.repo,
            target_number=number,
            trigger_comment=req.trigger_comment_body,
            llm_provider=provider,
            llm_api_base=base,
            llm_model=model,
            llm_api_key=worker_cfg.llm_api_key,
            created_at=time.time(),
        )
        _enable_job_billing(
            job,
            _store.find_provider_config_for_repo(owner=target.owner, repo=target.repo),
        )
        job.loop = loop
        _store.insert_job(
            id=job.id,
            user=job.user,
            target_owner=job.target_owner,
            target_repo=job.target_repo,
            target_number=job.target_number,
            trigger_comment=job.trigger_comment,
            llm_provider=job.llm_provider,
            llm_api_base=job.llm_api_base,
            llm_model=job.llm_model,
            created_at=job.created_at,
            status=job.status,
            task_spec_json=_json.dumps(job.task_spec),
        )
        with _jobs_lock:
            _jobs[job.id] = job
        _WEBHOOK_REVIEW_POOL.submit(_run_review_worker, job)
    return {"id": job.id, "url": url}


@app.post("/dashboard/traceback")
async def dashboard_traceback(request: Request) -> JSONResponse:
    loop = asyncio.get_running_loop()
    return await _dashboard_call(
        request,
        lambda client, target, body: _start_traceback_task(client, target, body, loop),
    )


def _start_traceback_task(client, target, body, loop):
    if not cfg.dashboard_interactive_tasks_enabled:
        raise dashboard_api.DashboardError(404, "interactive_tasks_disabled")
    if not cfg.task_api_enabled:
        raise dashboard_api.DashboardError(404, "tasks_api_disabled")
    context, key = body.get("context"), body.get("idempotency_key")
    if not isinstance(context, str) or not 1 <= len(context) <= 50000:
        raise dashboard_api.DashboardError(400, "bad_context")
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9.-]{8,64}", key):
        raise dashboard_api.DashboardError(400, "bad_idempotency_key")
    dashboard_api._require_write(client, target, _dashboard_roles)
    job_id = uuid.uuid5(
        uuid.NAMESPACE_URL, f"slack-task:{target.repository}:{target.actor}:{key}"
    ).hex
    url = f"/tasks/{target.owner}/{target.repo}/{job_id}"
    with _dashboard_investigation_lock:
        if _store.load(job_id):
            return {"id": job_id, "url": url}
        recent = _store.list_for_user(target.actor)
        if sum(row["created_at"] > time.time() - 3600 for row in recent) >= 5:
            raise dashboard_api.DashboardError(429, "rate_limited")
        if any(row["status"] == "running" for row in recent):
            raise dashboard_api.DashboardError(409, "investigation_busy")
        try:
            worker_cfg, provider, base, model = _resolve_task_worker_cfg(
                target.owner, target.repo
            )
        except HTTPException as exc:
            raise dashboard_api.DashboardError(
                exc.status_code, str(exc.detail)
            ) from exc
        # Repository and intent are server-owned; Slack supplies only untrusted evidence.
        default_branch = client.get_repo(target.owner, target.repo).get(
            "default_branch"
        )
        if not default_branch:
            raise dashboard_api.DashboardError(502, "no_default_branch")
        req = build_task_request(
            {
                "base_ref": default_branch,
                "instruction": "Investigate the reported CI failure using the normal task investigation, reproduce, patch and verification flow. Explain the cause and propose the smallest safe fix. If evidence is insufficient, explain what is missing and propose no patch.",
                "context": context,
                "output": {"mode": "new_pr", "branch_prefix": "serge/slack"},
                "notifications": {"pr_created": False},
            },
            owner=target.owner,
            repo=target.repo,
        )
        req = dataclasses.replace(req, defer_pr=True)
        job = Job(
            id=job_id,
            user=target.actor,
            target_owner=target.owner,
            target_repo=target.repo,
            target_number=0,
            trigger_comment=req.instruction,
            llm_provider=provider,
            llm_api_base=base,
            llm_model=model,
            llm_api_key=worker_cfg.llm_api_key,
            created_at=time.time(),
            source="task",
            kind="task",
            task_spec={"interactive": True, "actor": target.actor},
        )
        _enable_job_billing(
            job,
            _store.find_provider_config_for_repo(owner=target.owner, repo=target.repo),
        )
        worker_cfg = dataclasses.replace(
            worker_cfg, llm_billing_session_id=_billing_session_id(job)
        )
        job.loop = loop
        _store.insert_job(
            id=job.id,
            user=job.user,
            target_owner=job.target_owner,
            target_repo=job.target_repo,
            target_number=0,
            trigger_comment=job.trigger_comment,
            llm_provider=provider,
            llm_api_base=base,
            llm_model=model,
            created_at=job.created_at,
            status=job.status,
            source="task",
            kind="task",
            task_spec_json=_json.dumps(job.task_spec),
        )
        with _jobs_lock:
            _jobs[job.id] = job
        worker = (
            _run_task_worker if cfg.task_execution == "inprocess" else _launch_task_pod
        )
        _TASK_POOL.submit(worker, job, worker_cfg, req)
    return {"id": job.id, "url": url}


def _owned_interactive_job(target, body):
    job_id = body.get("id")
    if not isinstance(job_id, str) or not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise dashboard_api.DashboardError(400, "bad_job_id")
    with _jobs_lock:
        job = _jobs.get(job_id)
    job = job or _load_job_from_store(job_id)
    if (
        job is None
        or job.user != target.actor
        or job.target_owner != target.owner
        or job.target_repo != target.repo
        or not job.task_spec.get("interactive")
    ):
        raise dashboard_api.DashboardError(404, "task_not_found")
    return job


@app.post("/dashboard/traceback/status")
async def dashboard_traceback_status(request: Request) -> JSONResponse:
    def operation(client, target, body):
        job = _owned_interactive_job(target, body)
        after = body.get("after", -1)
        if not isinstance(after, int):
            raise dashboard_api.DashboardError(400, "bad_cursor")
        with job.history_lock:
            steps = [
                dict(e) for e in job.history if e["kind"] == "step" and e["seq"] > after
            ]
        return {
            "id": job.id,
            "status": job.status,
            "steps": steps,
            "result": job.task_result,
            "error": job.error,
        }

    return await _dashboard_call(request, operation)


@app.post("/dashboard/traceback/decision")
async def dashboard_traceback_decision(request: Request) -> JSONResponse:
    return await _dashboard_call(request, _decide_traceback_task)


def _decide_traceback_task(client, target, body):
    if not (cfg.task_api_enabled and cfg.dashboard_interactive_tasks_enabled):
        raise dashboard_api.DashboardError(404, "interactive_tasks_disabled")
    dashboard_api._require_write(client, target, dashboard_api.RoleCache(ttl=0))
    if body.get("decision") not in {"approve", "decline"}:
        raise dashboard_api.DashboardError(400, "bad_decision")
    with _dashboard_investigation_lock:
        job = _owned_interactive_job(target, body)
        if job.status in {"published", "declined"}:
            return {"status": job.status, "result": job.task_result}
        if job.status != "awaiting_approval" or time.time() - job.created_at > 86400:
            raise dashboard_api.DashboardError(409, "approval_not_available")
        if body["decision"] == "decline":
            job.status = "declined"
            _store.update_status(job.id, job.status)
            return {"status": "declined"}
        result = dict(job.task_result or {})
        branch, sha = result.get("branch"), result.get("commit_sha")
        if (
            not isinstance(branch, str)
            or not branch.startswith("serge/slack-")
            or not sha
        ):
            raise dashboard_api.DashboardError(409, "invalid_candidate")
        if client.get_ref_sha(target.owner, target.repo, f"heads/{branch}") != sha:
            raise dashboard_api.DashboardError(409, "candidate_changed")
        proposal = result["proposal"]
        # Recover an HTTP timeout or process crash after GitHub created the PR.
        found = client.find_pull_request_by_head(target.owner, target.repo, branch)
        pr = found or client.create_pull_request(
            target.owner,
            target.repo,
            title=proposal["title"],
            head=branch,
            base=proposal["base"],
            body=proposal["body"],
            draft=True,
        )
        if pr.get("draft"):
            client.mark_pull_request_ready(pr["node_id"])
        result.update(
            pr_number=pr["number"], url=pr["html_url"], awaiting_approval=False
        )
        job.task_result = result
        job.status = "published"
        _store.save_task_result(job.id, _json.dumps(result))
        _store.update_status(job.id, job.status)
        return {"status": job.status, "result": result}


@app.post("/dashboard/investigate")
async def dashboard_investigate(request: Request) -> JSONResponse:
    loop = asyncio.get_running_loop()
    return await _dashboard_call(
        request,
        lambda client, target, body: _queue_dashboard_investigation(
            client, target, body, loop
        ),
    )


@app.post("/dashboard/permission")
async def dashboard_permission(request: Request) -> JSONResponse:
    return await _dashboard_call(
        request,
        lambda client, target, body: dashboard_api.permission(
            client, target, _dashboard_roles
        ),
    )


@app.post("/dashboard/mic-progress")
async def dashboard_mic_progress(request: Request) -> JSONResponse:
    if not (cfg.dashboard_api_token and cfg.dashboard_mic_progress_url):
        raise HTTPException(status_code=404, detail="progress_disabled")
    authorization = request.headers.get("authorization", "")
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing_oidc_token")
    try:
        claims = await asyncio.to_thread(
            verify_token,
            authorization[7:],
            issuer="https://token.actions.githubusercontent.com",
            audience=mic_progress.AUDIENCE,
        )
        raw = await request.body()
        if len(raw) > 8192:
            raise ValueError("progress_too_large")
        payload = mic_progress.verified_progress(claims, json.loads(raw))
    except OIDCError:
        raise HTTPException(status_code=401, detail="invalid_oidc_token") from None
    except (ValueError, TypeError):
        raise HTTPException(status_code=403, detail="invalid_progress") from None
    try:
        result = await asyncio.to_thread(
            mic_progress.relay,
            cfg.dashboard_mic_progress_url,
            cfg.dashboard_api_token,
            payload,
        )
    except Exception:
        raise HTTPException(status_code=503, detail="progress_unavailable") from None
    return JSONResponse(result)


@app.post("/dashboard/itf-work")
async def dashboard_itf_work(request: Request) -> JSONResponse:
    """The nightly integration-failure triage marks (or frees) the tests it
    handed to serge on the dashboard's Fix failures page (itf_work)."""
    if not (cfg.dashboard_api_token and cfg.dashboard_itf_work_url):
        raise HTTPException(status_code=404, detail="itf_work_disabled")
    authorization = request.headers.get("authorization", "")
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing_oidc_token")
    try:
        claims = await asyncio.to_thread(
            verify_token,
            authorization[7:],
            issuer=cfg.task_oidc_issuer,
            audience=cfg.task_oidc_audience,
        )
    except OIDCError:
        raise HTTPException(status_code=401, detail="invalid_oidc_token") from None
    try:
        raw = await request.body()
        if len(raw) > 65536:
            raise ValueError("body_too_large")
        payload = itf_work.verified_work(claims, json.loads(raw))
    except PermissionError:
        raise HTTPException(status_code=403, detail="workflow_not_allowed") from None
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="invalid_itf_work") from None
    try:
        result = await asyncio.to_thread(
            itf_work.relay,
            cfg.dashboard_itf_work_url,
            cfg.dashboard_api_token,
            payload,
        )
    except Exception:
        log.warning("itf-work relay to the dashboard failed", exc_info=True)
        raise HTTPException(status_code=503, detail="dashboard_unavailable") from None
    return JSONResponse(result)


@app.post("/dashboard/runs/cancel")
async def dashboard_cancel_run(request: Request) -> JSONResponse:
    return await _dashboard_call(
        request,
        lambda client, target, body: dashboard_api.cancel_run(
            client,
            target,
            body,
            cancel_workflows=cfg.dashboard_cancel_workflows,
            cache=_dashboard_roles,
        ),
    )


@app.post("/dashboard/workflows/dispatch")
async def dashboard_dispatch_workflow(request: Request) -> JSONResponse:
    return await _dashboard_call(
        request,
        lambda client, target, body: dashboard_api.dispatch_workflow(
            client,
            target,
            body,
            dispatch_workflows=cfg.dashboard_dispatch_workflows,
            cache=_dashboard_roles,
        ),
    )


@app.post("/reviews")
async def submit_review(request: Request) -> JSONResponse:
    _require_same_origin(request)
    user = _require_user(request)
    payload = await request.json()
    pr_ref = (payload.get("pr") or "").strip()
    trigger_comment = (payload.get("comment") or "").strip()
    if not pr_ref:
        raise HTTPException(status_code=400, detail="pr_required")
    if not trigger_comment:
        trigger_comment = f"{cfg.mention_trigger} please review"

    if len(trigger_comment) > _MAX_TRIGGER_COMMENT_CHARS:
        raise HTTPException(status_code=413, detail="comment_too_long")
    owner, repo, number = _parse_pr_ref(pr_ref)
    llm_provider = _parse_provider(payload)
    llm_max_input_tokens = _parse_max_input_tokens(payload)
    # Stash any newly-discovered orgs on the eventual response so a
    # SAML-protected user doesn't pay the App-membership round-trip on
    # every subsequent submission.
    session_response = JSONResponse({})
    user_orgs = _effective_user_orgs_for_repo(
        request,
        session_response,
        user,
        owner,
        repo,
    )
    matched = _store.find_provider_config(
        user=user,
        user_orgs=user_orgs,
        owner=owner,
        repo=repo,
        provider=llm_provider,
    )
    if matched is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"No provider config grants you access to '{owner}/{repo}' "
                f"with provider '{llm_provider}'. Add one at /admin."
            ),
        )
    # Per-config api_base wins for custom; built-ins use the static map.
    llm_api_base = _api_base_for_provider(
        llm_provider,
        custom_base=matched.get("api_base") or payload.get("llm_base_url"),
    )
    # User-supplied model > config default_model > static per-provider default.
    requested_model = (payload.get("llm_model") or "").strip()
    llm_model = (
        requested_model
        or (matched.get("default_model") or "").strip()
        or _LLM_PROVIDER_DEFAULT_MODELS.get(llm_provider, "")
    ) or None

    job = Job(
        id=uuid.uuid4().hex,
        user=user,
        target_owner=owner,
        target_repo=repo,
        target_number=number,
        trigger_comment=trigger_comment,
        llm_provider=llm_provider,
        llm_api_base=llm_api_base,
        llm_model=llm_model,
        created_at=time.time(),
        llm_api_key=matched["api_key"],
        llm_max_input_tokens=llm_max_input_tokens,
    )
    _enable_job_billing(job, matched)
    job.loop = asyncio.get_running_loop()
    with _jobs_lock:
        _jobs[job.id] = job
    _store.insert_job(
        id=job.id,
        user=job.user,
        target_owner=job.target_owner,
        target_repo=job.target_repo,
        target_number=job.target_number,
        trigger_comment=job.trigger_comment,
        llm_provider=job.llm_provider,
        llm_api_base=job.llm_api_base,
        llm_model=job.llm_model,
        created_at=job.created_at,
        status=job.status,
        task_spec_json=_json.dumps(job.task_spec),
    )
    _prune_store()
    threading.Thread(
        target=_run_review_worker, args=(job,), name=f"job-{job.id}", daemon=True
    ).start()
    log.info(
        "queued job %s for %s/%s#%d by %s using %s model=%s base=%s",
        job.id,
        owner,
        repo,
        number,
        user,
        llm_provider,
        llm_model or "<auto>",
        llm_api_base,
    )
    final = JSONResponse(
        {
            "id": job.id,
            "owner": owner,
            "repo": repo,
            "number": number,
            "url": f"/reviews/{owner}/{repo}/{number}/{job.id}",
        }
    )
    cookie = session_response.headers.get("set-cookie")
    if cookie:
        final.raw_headers.append((b"set-cookie", cookie.encode("latin-1")))
    return final


def _parse_pr_ref(ref: str) -> tuple[str, str, int]:
    """Accept "owner/repo#123", "owner/repo/pull/123", or a full GitHub
    URL. Return (owner, repo, number) or raise HTTPException 400."""
    s = ref.strip()
    if s.startswith("http"):
        # https://github.com/owner/repo/pull/123 (optionally with /files etc.)
        try:
            parts = s.split("github.com/", 1)[1].split("/")
            owner, repo = parts[0], parts[1]
            if parts[2] not in ("pull", "pulls"):
                raise ValueError("not a pull URL")
            number = int(parts[3])
            return _validate_pr_ref(owner, repo, number)
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"bad_pr_url: {exc}") from exc
    if "#" in s:
        repo_part, num_part = s.split("#", 1)
        if "/" not in repo_part:
            raise HTTPException(status_code=400, detail="bad_pr_ref")
        owner, repo = repo_part.split("/", 1)
        try:
            return _validate_pr_ref(owner, repo, int(num_part))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="bad_pr_number") from exc
    if "/" in s and s.count("/") >= 3 and "pull" in s.split("/"):
        parts = s.split("/")
        try:
            i = parts.index("pull")
            return _validate_pr_ref(parts[i - 2], parts[i - 1], int(parts[i + 1]))
        except (ValueError, IndexError) as exc:
            raise HTTPException(status_code=400, detail="bad_pr_ref") from exc
    raise HTTPException(status_code=400, detail="bad_pr_ref")


def _validate_pr_ref(owner: str, repo: str, number: int) -> tuple[str, str, int]:
    if not _GH_NAME_RE.match(owner) or not _GH_NAME_RE.match(repo):
        raise HTTPException(status_code=400, detail="bad_pr_ref")
    if number < 1 or number > 10_000_000:
        raise HTTPException(status_code=400, detail="bad_pr_number")
    return owner, repo, number


def _get_owned_job(
    request: Request, owner: str, repo: str, number: int, job_id: str
) -> Job:
    """Resolve a job by its full {owner}/{repo}/{number}/{id} URL. Ensures
    the path identifiers match the job's actual target so users can't
    poke at someone else's job by guessing IDs, and so stale links
    fail-fast instead of silently serving the wrong PR's data.

    Prefers the live in-memory entry (which carries the SSE queue + replay
    history for running streams). Falls back to the SQLite store so
    finished jobs survive a process restart."""
    user = _require_user(request)
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        job = _load_job_from_store(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job_not_found")
    # Webhook jobs are kicked off by a GitHub comment, not a logged-in
    # user, so there is no real owner — any authenticated viewer may
    # follow them (the journal already exposes them cross-user). UI jobs
    # stay private to the submitter, except admins (WEB_ADMIN_USERS) may
    # follow any user's review via a shared link.
    if job.source != "webhook" and job.user != user and not _is_admin(user):
        raise HTTPException(status_code=403, detail="not_your_job")
    if (
        job.target_owner != owner
        or job.target_repo != repo
        or job.target_number != number
    ):
        raise HTTPException(status_code=404, detail="job_target_mismatch")
    return job


def _load_job_from_store(job_id: str) -> Optional[Job]:
    """Reconstruct a finished Job from the SQLite row. The live-only
    fields (queue, loop) stay at their defaults — the SSE generator
    handles the "no live tail" case by replaying history and stopping."""
    row = _store.load(job_id)
    if row is None:
        return None
    job = Job(
        id=row["id"],
        user=row["user"],
        target_owner=row["target_owner"],
        target_repo=row["target_repo"],
        target_number=row["target_number"],
        trigger_comment=row["trigger_comment"],
        llm_provider=row.get("llm_provider") or _infer_llm_provider(cfg.llm_api_base),
        llm_api_base=row.get("llm_api_base") or cfg.llm_api_base,
        llm_model=row.get("llm_model") or cfg.llm_model,
        created_at=row["created_at"],
        status=row["status"],
        source=row.get("source") or "web",
        kind=row.get("kind") or "review",
        error=row["error"],
        raw_llm_output=row["raw_llm_output"],
        draft=decode_draft(row["draft_json"]) if row.get("draft_json") else None,
        review_edits=_safe_json_obj(row.get("review_edits_json")),
        published_draft=(
            decode_draft(row["published_draft_json"])
            if row.get("published_draft_json")
            else None
        ),
    )
    job.task_spec = _safe_json_obj(row.get("task_spec_json"))
    job.task_result = _safe_json_obj(row.get("result_json"))
    job.session = dict(row.get("session") or {})
    job.history = list(row.get("history") or [])
    return job


def _safe_json_obj(raw: Optional[str]) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    try:
        obj = _json.loads(raw)
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


@app.get("/reviews/{owner}/{repo}/{number}/{job_id}")
def review_page(
    request: Request, owner: str, repo: str, number: int, job_id: str
) -> Response:
    # Ownership is enforced by the JSON endpoints; the HTML page is
    # static and safe to serve to any logged-in user.
    _require_user(request)
    return _serve_static("review.html")


@app.get("/reviews/{owner}/{repo}/{number}/{job_id}/info")
def review_info(
    request: Request, owner: str, repo: str, number: int, job_id: str
) -> JSONResponse:
    job = _get_owned_job(request, owner, repo, number, job_id)
    return JSONResponse(
        {
            "id": job.id,
            "status": job.status,
            "target": f"{job.target_owner}/{job.target_repo}#{job.target_number}",
            "trigger_comment": job.trigger_comment,
            "llm_provider": job.llm_provider,
            "llm_base_url": job.llm_api_base,
            "llm_model": job.llm_model or "",
            "error": job.error,
            "billing": _job_billing(job),
        }
    )


@app.get("/reviews/{owner}/{repo}/{number}/{job_id}/draft")
def review_draft(
    request: Request, owner: str, repo: str, number: int, job_id: str
) -> JSONResponse:
    job = _get_owned_job(request, owner, repo, number, job_id)
    if job.draft is None:
        return JSONResponse({"status": job.status, "error": job.error, "draft": None})
    return JSONResponse(
        {
            "status": job.status,
            "error": job.error,
            "draft": _draft_to_dict(job.draft),
            "audit": _review_audit_to_dict(job),
        }
    )


def _draft_to_dict(draft: ReviewDraft) -> dict[str, Any]:
    return {
        "owner": draft.owner,
        "repo": draft.repo,
        "number": draft.number,
        "head_sha": draft.head_sha,
        "summary": draft.summary,
        "event": draft.event,
        "rejected_count": draft.rejected_count,
        "metrics_line": draft.metrics_line,
        "model": draft.model,
        "version": __version__,
        "comments": [dataclasses.asdict(c) for c in draft.comments],
    }


def _review_audit_to_dict(job: Job) -> dict[str, Any]:
    published = job.published_draft
    changed: dict[str, Any] = {
        "summary": False,
        "event": False,
        "edited_comment_ids": [],
        "discarded_comment_ids": [],
    }
    if job.draft is not None and published is not None:
        changed = _review_changes(job.draft, published)
    return {
        "trigger_comment": job.trigger_comment,
        "generated_draft": _draft_to_dict(job.draft) if job.draft else None,
        "published_draft": _draft_to_dict(published) if published else None,
        "review_edits": job.review_edits,
        "changes": changed,
        "trace": [
            {"kind": e.get("kind"), "text": e.get("text"), "ts": e.get("ts")}
            for e in job.history
            if e.get("kind") not in _NOISY_KINDS
        ],
    }


def _review_changes(generated: ReviewDraft, published: ReviewDraft) -> dict[str, Any]:
    generated_comments = {c.id: c for c in generated.comments}
    published_comments = {c.id: c for c in published.comments}
    edited_comment_ids = [
        c.id
        for c in published.comments
        if c.id in generated_comments and c.body != generated_comments[c.id].body
    ]
    discarded_comment_ids = [
        c.id for c in generated.comments if c.id not in published_comments
    ]
    return {
        "summary": published.summary != generated.summary,
        "event": published.event != generated.event,
        "edited_comment_ids": edited_comment_ids,
        "discarded_comment_ids": discarded_comment_ids,
    }


@app.get("/reviews/{owner}/{repo}/{number}/{job_id}/stream")
async def review_stream(
    request: Request, owner: str, repo: str, number: int, job_id: str
) -> StreamingResponse:
    job = _get_owned_job(request, owner, repo, number, job_id)

    async def generator():
        # Replay history first so reloads / late subscribers see the full
        # transcript. For finished jobs we strip token/reasoning chunks:
        # the worker may have emitted 10^5 of them on a huge PR (see
        # _NOISY_HISTORY_CAP) and replaying them on every reload freezes
        # the page. The draft is what matters once the job is done; the
        # remaining structural events still show clone/fetch/llm/tool
        # progress so the console isn't blank.
        last_id = _last_event_id(request)
        finished = job.status in ("done", "error", "discarded", "published")
        with job.history_lock:
            if finished:
                replay = [e for e in job.history if e["kind"] not in _NOISY_KINDS]
            else:
                replay = list(job.history)
        if last_id is not None:
            # Reconnect: only replay events the client hasn't seen.
            replay = [e for e in replay if e.get("seq", -1) > last_id]
        for event in replay:
            yield _sse_format(event)
        # If the job already finished while we were replaying, stop here.
        if finished:
            # Make sure the final "done" event is included.
            if not any(e.get("kind") == "done" for e in replay):
                yield _sse_format({"kind": "done", "text": ""})
            return
        # Otherwise, stream live events. Use a short timeout so a client
        # disconnect propagates quickly.
        while True:
            if await request.is_disconnected():
                return
            try:
                event = await asyncio.wait_for(job.queue.get(), timeout=15.0)
            except asyncio.TimeoutError:
                # Heartbeat keeps proxies (nginx, cloudflare) from closing
                # the connection on idle long streams.
                yield ": keepalive\n\n"
                continue
            yield _sse_format(event)
            if event.get("kind") == "done":
                return

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        generator(), media_type="text/event-stream", headers=headers
    )


def _last_event_id(request: Request) -> Optional[int]:
    """The browser sends Last-Event-ID automatically when EventSource
    reconnects. Return it as an int so the stream can resume just past it
    instead of replaying the whole transcript (which doubled the console)."""
    raw = request.headers.get("last-event-id")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _sse_format(event: dict[str, Any]) -> str:
    kind = event.get("kind", "log")
    text = event.get("text", "")
    seq = event.get("seq")
    # The `id:` lets the browser resume via Last-Event-ID after a dropped
    # connection instead of replaying from the top (the doubled-lines bug).
    id_line = f"id: {seq}\n" if seq is not None else ""
    # Use SSE event= for non-default kinds; "log" stays the default
    # message event so the browser handler doesn't need to special-case.
    if kind == "log":
        return f"{id_line}data: {_json_inline(text)}\n\n"
    return f"{id_line}event: {kind}\ndata: {_json_inline(text)}\n\n"


def _json_inline(s: str) -> str:
    # SSE data lines can't contain bare newlines; encode as JSON so the
    # client gets a well-defined string back.
    return _json.dumps(s, ensure_ascii=False)


@app.post("/reviews/{owner}/{repo}/{number}/{job_id}/publish")
async def publish(
    request: Request, owner: str, repo: str, number: int, job_id: str
) -> JSONResponse:
    _require_same_origin(request)
    job = _get_owned_job(request, owner, repo, number, job_id)
    if job.draft is None:
        raise HTTPException(status_code=409, detail="draft_not_ready")
    payload = await request.json()
    edits = _edits_from_payload(payload, job.draft)
    assert cfg.github_app_id and cfg.github_private_key
    installation_id = installation_id_for_repo(
        cfg.github_app_id,
        cfg.github_private_key,
        job.draft.owner,
        job.draft.repo,
    )
    token = installation_token(
        cfg.github_app_id, cfg.github_private_key, installation_id
    )
    gh = GitHubClient(token)
    # Persist exactly what publish_review posted — including any APPROVE ->
    # COMMENT downgrade — instead of re-deriving the draft separately (which
    # could drift from the publish path).
    try:
        job.published_draft = publish_review(cfg, gh, job.draft, edits=edits)
    except EmptyReviewError as exc:
        # 409: the human can still fix this by editing the summary in the UI
        # and hitting publish again, so it's a conflict, not a server error.
        log.warning("publish refused for job %s: %s", job.id, exc)
        raise HTTPException(status_code=409, detail="empty_review") from exc
    job.status = "published"
    job.review_edits = _review_edits_to_dict(edits)
    _store.update_status(job.id, "published")
    _store.save_published_review(
        job.id,
        edits=job.review_edits,
        published_draft=job.published_draft,
    )
    return JSONResponse({"status": "published"})


def _edits_from_payload(payload: dict[str, Any], draft: ReviewDraft) -> ReviewEdits:
    summary = payload.get("summary")
    if summary is not None and not isinstance(summary, str):
        raise HTTPException(status_code=400, detail="summary_must_be_string")
    event = payload.get("event")
    if event is not None and event not in ("COMMENT", "REQUEST_CHANGES", "APPROVE"):
        raise HTTPException(status_code=400, detail="bad_event")
    # APPROVE can be picked by the model from attacker-controlled diff/body,
    # so unless the operator has opted in via ALLOW_APPROVE we refuse to
    # publish it — even if a distracted reviewer clicked through.
    if event == "APPROVE" and not cfg.allow_approve:
        raise HTTPException(status_code=403, detail="approve_disabled")
    overrides_raw = payload.get("comment_overrides") or {}
    if not isinstance(overrides_raw, dict):
        raise HTTPException(status_code=400, detail="comment_overrides_must_be_object")
    discarded_raw = payload.get("discarded_comment_ids") or []
    if not isinstance(discarded_raw, list):
        raise HTTPException(status_code=400, detail="discarded_must_be_array")

    known_ids = {c.id for c in draft.comments}
    overrides = {
        k: v
        for k, v in overrides_raw.items()
        if isinstance(k, str) and k in known_ids and isinstance(v, str)
    }
    discarded = {k for k in discarded_raw if isinstance(k, str) and k in known_ids}
    return ReviewEdits(
        summary=summary,
        event=event,
        comment_overrides=overrides,
        discarded_comment_ids=discarded,
    )


def _review_edits_to_dict(edits: ReviewEdits) -> dict[str, Any]:
    return {
        "summary": edits.summary,
        "event": edits.event,
        "comment_overrides": dict(edits.comment_overrides),
        "discarded_comment_ids": sorted(edits.discarded_comment_ids),
    }


@app.post("/reviews/{owner}/{repo}/{number}/{job_id}/discard")
def discard(
    request: Request, owner: str, repo: str, number: int, job_id: str
) -> JSONResponse:
    """Discard a draft entirely — removes it from both the in-memory
    registry and the SQLite store. Refusing a draft shouldn't clutter
    the user's history with dead rows; if they want a record, they
    should publish instead."""
    _require_same_origin(request)
    job = _get_owned_job(request, owner, repo, number, job_id)
    with _jobs_lock:
        _jobs.pop(job.id, None)
    _store.delete(job.id)
    return JSONResponse({"status": "discarded"})


# ---------------------------------------------------------------------------
# Tasks views: any authenticated user may follow a task (they are kicked
# off by a machine via OIDC, not by a UI user, so there is no per-user
# ownership to enforce — same posture as webhook reviews).
# ---------------------------------------------------------------------------
def _get_task_job(request: Request, owner: str, repo: str, job_id: str) -> Job:
    _require_user(request)
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        job = _load_job_from_store(job_id)
    if job is None or job.kind != "task":
        raise HTTPException(status_code=404, detail="task_not_found")
    if job.target_owner != owner or job.target_repo != repo:
        raise HTTPException(status_code=404, detail="task_target_mismatch")
    return job


@app.get("/tasks/{owner}/{repo}/{job_id}")
def task_page(request: Request, owner: str, repo: str, job_id: str) -> Response:
    _require_user(request)
    return _serve_static("task.html")


@app.get("/tasks/{owner}/{repo}/{job_id}/info")
def task_info(request: Request, owner: str, repo: str, job_id: str) -> JSONResponse:
    job = _get_task_job(request, owner, repo, job_id)
    with job.history_lock:
        history = list(job.history)
    trace = [
        {"kind": e.get("kind"), "text": e.get("text"), "ts": e.get("ts")}
        for e in history
        if e.get("kind") not in _NOISY_KINDS
    ]
    # Derived server-side rather than in the page: these are parsers over an
    # event vocabulary this repo owns, and a parser that lives in a <script>
    # block is one nothing tests. See reviewbot.task_report.
    return JSONResponse(
        {
            "id": job.id,
            "status": job.status,
            "target": f"{job.target_owner}/{job.target_repo}",
            "kind": job.kind,
            "instruction": job.trigger_comment,
            "instruction_sections": split_instruction(job.trigger_comment),
            "spec": job.task_spec,
            "result": job.task_result,
            "llm_provider": job.llm_provider,
            "llm_base_url": job.llm_api_base,
            "llm_model": job.llm_model or "",
            "error": job.error,
            "session": job.session or None,
            "billing": _job_billing(job),
            "steps": build_steps(history),
            "tools": build_tool_usage(history),
            "trace": trace,
        }
    )


_billing_lock = threading.Lock()


def _enable_job_billing(job: Job, provider: Optional[dict[str, Any]]) -> None:
    if (
        job.llm_provider != "hf"
        or urllib.parse.urlsplit(job.llm_api_base).hostname != "router.huggingface.co"
    ):
        return
    if job.task_spec is None:
        job.task_spec = {}
    job.task_spec["billing"] = {
        # HF silently discards session headers that are not valid UUIDs.
        # Persist once so every runner/round and billing lookup shares this ID.
        "session_id": str(uuid.uuid4()),
        "bill_to": _llm_bill_to_for_provider(job.llm_provider),
        "provider_config_id": provider["id"] if provider else None,
    }


def _billing_session_id(job: Job) -> Optional[str]:
    return ((job.task_spec or {}).get("billing") or {}).get("session_id")


def _job_billing(job: Job) -> dict[str, Any]:
    """This job's HF-reported cost, cached in the store for 60s."""
    metadata = (job.task_spec or {}).get("billing")
    if not metadata:
        return {"status": "untracked", "cost_usd": None}
    with _billing_lock:
        cached = _safe_json_obj((_store.load(job.id) or {}).get("billing_json"))
        now = time.time()
        if cached and now - cached.get("checked_at", 0) < 60:
            return cached
        config_id = metadata.get("provider_config_id")
        provider = _store.get_provider_config(config_id) if config_id else None
        api_key = (
            provider["api_key"] if provider and provider["provider"] == "hf" else None
        )
        if not config_id:
            api_key = cfg.llm_api_key
        if api_key:
            result = fetch_session_cost(
                api_key=api_key,
                bill_to=metadata.get("bill_to"),
                session_id=metadata["session_id"],
                created_at=job.created_at,
                now=now,
            )
        else:
            result = {"status": "unavailable", "cost_usd": None, "checked_at": now}
        if (
            cached
            and cached.get("cost_usd") is not None
            and result["status"] != "reported"
        ):
            # Keep the last known bill through an outage or key rotation.
            result = {**cached, "status": "stale", "checked_at": now}
        elif result["status"] == "reported":
            result["reported_at"] = now
        _store.save_billing(job.id, result)
        return result


# Bound on the normalize output returned by /status. The transformers checker
# output is tail-informative (the failing checker's traceback, then the
# "N failed: <name>" summary), so keep the END, not the head.
_VALIDATION_STATUS_CHARS = 8_000


def _last_validation_error(row: Optional[dict], kind: str) -> Optional[str]:
    """The most recent validation event of ``kind`` from persisted task history,
    tail-bounded — or None when that gate never rejected a patch.

    Why /status carries this at all: the normalize gate is the single most
    common reason a dispatched task opens no PR, and on the ``error`` path the
    terminal ``error`` string describes only the *last* thing that went wrong
    (e.g. "LLM returned unparseable output") — the normalizer failure that
    actually doomed the run is buried in the history and invisible to the
    caller. Surfacing it lets the dispatcher explain the outcome without a
    dashboard round trip. Derived from history rather than a new column so it
    works for jobs already on disk.
    """
    history = (row or {}).get("history") or []
    for event in reversed(history):
        if isinstance(event, dict) and event.get("kind") == kind:
            text = (event.get("text") or "").strip()
            if not text:
                return None
            if len(text) <= _VALIDATION_STATUS_CHARS:
                return text
            omitted = len(text) - _VALIDATION_STATUS_CHARS
            return (
                f"--- omitted {omitted} leading chars of validation output ---\n\n"
                + text[-_VALIDATION_STATUS_CHARS:].lstrip()
            )
    return None


def _last_normalize_error(row: Optional[dict]) -> Optional[str]:
    return _last_validation_error(row, "normalize_error")


def _last_patch_apply_error(row: Optional[dict]) -> Optional[str]:
    return _last_validation_error(row, "patch_apply_error")


@app.get("/tasks/{owner}/{repo}/{job_id}/status")
def task_status(request: Request, owner: str, repo: str, job_id: str) -> JSONResponse:
    """Machine-facing task status, authorized by GitHub Actions OIDC (same as
    ``POST /tasks``) rather than a web session — so the caller that dispatched a
    task can poll its terminal outcome. The ``/info`` sibling requires a browser
    session; this one accepts the OIDC bearer the dispatcher already holds.

    Authorized on the token's ``repository`` claim: a run can only read tasks it
    could have dispatched for its own repo. Returns the job ``status``
    (``running``/``published``/``no_fix``/``error``/…), the ``result`` (patch/PR
    details on ``published``), and ``error`` — enough for the triage reconciler
    to mark a group ``no_fix`` in the tracking issue instead of waiting on a PR
    that never comes."""
    if not cfg.task_api_enabled:
        raise HTTPException(status_code=404, detail="tasks_api_disabled")

    token = _bearer_token(request)
    try:
        claims = verify_token(
            token,
            issuer=cfg.task_oidc_issuer,
            audience=cfg.task_oidc_audience,
        )
    except OIDCError as exc:
        raise HTTPException(status_code=401, detail=f"oidc_verification_failed: {exc}")

    # The OIDC repository claim is authoritative — the caller may only read tasks
    # for the repo its token was minted for, and it must match the path.
    if claims.repository.lower() != f"{owner}/{repo}".lower():
        raise HTTPException(status_code=403, detail="repo_claim_mismatch")

    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        job = _load_job_from_store(job_id)
    if job is None or job.kind != "task":
        raise HTTPException(status_code=404, detail="task_not_found")
    if job.target_owner != owner or job.target_repo != repo:
        raise HTTPException(status_code=404, detail="task_target_mismatch")

    # Token counts live on the persisted row (written at finish), not the
    # in-memory Job — load them so the triage reconciler can render a per-group
    # spending recap. None while the task is still running; that is fine.
    row = _store.load(job_id)
    return JSONResponse(
        {
            "id": job.id,
            "status": job.status,
            "target": f"{job.target_owner}/{job.target_repo}",
            "result": job.task_result,
            "error": job.error,
            "normalizer_error": _last_normalize_error(row),
            "patch_apply_error": _last_patch_apply_error(row),
            "model": job.llm_model,
            "prompt_tokens": (row or {}).get("prompt_tokens"),
            "completion_tokens": (row or {}).get("completion_tokens"),
            "billing": _job_billing(job),
            # Agent-loop counters for the whole job, so the triage reconciler can
            # report *why* a group came back no_fix — a guard ending the session
            # reads very differently from the model deciding it had no fix.
            "session": (row or {}).get("session") or job.session or {},
        }
    )


@app.post("/tasks/{owner}/{repo}/pulls/{number}/close")
async def close_task_pr(
    request: Request, owner: str, repo: str, number: int
) -> JSONResponse:
    """Close one of serge's own task PRs that the dispatcher reports is no
    longer needed (target tests pass on main, or a newer PR covers them).

    Same caller and authorization as ``POST /tasks``: a GitHub Actions OIDC
    bearer whose ``repository`` claim names this repo, which must have opted
    into task writes. No LLM and no job: one comment and one close, made with
    serge's App. What serge may close is checked in
    :func:`task_pr_close.close_task_pr`."""
    if not cfg.task_api_enabled:
        raise HTTPException(status_code=404, detail="tasks_api_disabled")

    token = _bearer_token(request)
    try:
        claims = verify_token(
            token,
            issuer=cfg.task_oidc_issuer,
            audience=cfg.task_oidc_audience,
        )
    except OIDCError as exc:
        raise HTTPException(status_code=401, detail=f"oidc_verification_failed: {exc}")
    if claims.repository.lower() != f"{owner}/{repo}".lower():
        raise HTTPException(status_code=403, detail="repo_claim_mismatch")
    if not _GH_NAME_RE.match(owner) or not _GH_NAME_RE.match(repo):
        raise HTTPException(status_code=400, detail="bad_repository")
    matched = _store.find_provider_config_for_repo(owner=owner, repo=repo)
    if matched is None or not matched.get("task_write_enabled"):
        raise HTTPException(status_code=403, detail="task_writes_not_enabled")
    if not (cfg.github_app_id and cfg.github_private_key):
        raise HTTPException(status_code=500, detail="github_app_not_configured")

    try:
        payload = await request.json()
    except Exception:
        payload = None

    def run() -> dict:
        gh_token = installation_token_for_repo(
            cfg.github_app_id, cfg.github_private_key, owner, repo
        )
        return task_pr_close.close_task_pr(
            GitHubClient(gh_token), owner, repo, number, payload
        )

    try:
        result = await asyncio.to_thread(run)
    except task_pr_close.ClosePRError as exc:
        return JSONResponse(status_code=exc.status, content={"detail": exc.detail})
    except AppNotInstalledError as exc:
        return JSONResponse(status_code=502, content={"detail": str(exc)})
    except Exception:  # noqa: BLE001 — a GitHub failure, never a 500 trace
        log.exception("closing %s/%s#%s failed", owner, repo, number)
        return JSONResponse(status_code=502, content={"detail": "github_error"})
    log.info(
        "task PR %s/%s#%s close requested by %s: %s",
        owner,
        repo,
        number,
        claims.workflow_ref or claims.actor,
        result,
    )
    return JSONResponse(result)


@app.get("/tasks/{owner}/{repo}/{job_id}/stream")
async def task_stream(
    request: Request, owner: str, repo: str, job_id: str
) -> StreamingResponse:
    job = _get_task_job(request, owner, repo, job_id)

    async def generator():
        last_id = _last_event_id(request)
        finished = job.status in ("done", "error", "discarded", "published")
        with job.history_lock:
            if finished:
                replay = [e for e in job.history if e["kind"] not in _NOISY_KINDS]
            else:
                replay = list(job.history)
        if last_id is not None:
            # Reconnect: only replay events the client hasn't seen.
            replay = [e for e in replay if e.get("seq", -1) > last_id]
        for event in replay:
            yield _sse_format(event)
        if finished:
            if not any(e.get("kind") == "done" for e in replay):
                yield _sse_format({"kind": "done", "text": ""})
            return
        while True:
            if await request.is_disconnected():
                return
            try:
                event = await asyncio.wait_for(job.queue.get(), timeout=15.0)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            yield _sse_format(event)
            if event.get("kind") == "done":
                return

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Suppress an unused-import warning for DraftComment (re-exported via
# dataclasses.asdict in _draft_to_dict, but pyright loses track).
_ = DraftComment


def main() -> int:
    """Console entry point: runs uvicorn on 0.0.0.0:PORT."""
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(
        "reviewbot.webapp:app",
        host="0.0.0.0",
        port=port,
        workers=1,  # single worker — in-memory jobs registry
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
