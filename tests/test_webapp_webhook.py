import hashlib
import hmac
import importlib
import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from unittest.mock import Mock, patch

try:
    from fastapi.testclient import TestClient
except ModuleNotFoundError:  # pragma: no cover - optional web extra
    TestClient = None


def _signature(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _issue_comment_payload(body: str = "@askserge the quality gate is red, fix the patch") -> dict:
    return {
        "action": "created",
        "installation": {"id": 1234},
        "comment": {
            "id": 9001,
            "body": body,
            "author_association": "MEMBER",
            "user": {"login": "maintainer"},
        },
        "issue": {
            "number": 42,
            "state": "open",
            "pull_request": {"url": "https://api.github.com/repos/acme/widgets/pulls/42"},
        },
        "repository": {"full_name": "acme/widgets"},
    }


def _inline_payload() -> dict:
    return {
        "action": "created",
        "installation": {"id": 1234},
        "comment": {
            "id": 3322017554,
            "body": "@askserge can you check this?",
            "author_association": "MEMBER",
            "user": {"login": "reviewer"},
            "path": "src/foo.py",
            "line": 68,
            "side": "RIGHT",
            "diff_hunk": "@@ -65,4 +65,4 @@",
        },
        "pull_request": {"number": 42, "state": "open"},
        "repository": {"full_name": "acme/widgets"},
    }


class WebappWebhookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        sys.modules.pop("reviewbot.webapp", None)

    def _import_webapp(self, **extra_env):
        env = {
            "DEV_NO_AUTH": "1",
            "GITHUB_APP_ID": "123",
            "GITHUB_PRIVATE_KEY": "dummy-private-key",
            "GITHUB_WEBHOOK_SECRET": "webhook-secret",
            "LLM_API_KEY": " llm-token\n",
            "WEB_STORE_PATH": os.path.join(self.tmpdir, "jobs.db"),
            "WEB_CLONE_CACHE_DIR": os.path.join(self.tmpdir, "clones"),
        }
        env.update(extra_env)
        with patch.dict(os.environ, env, clear=True):
            return importlib.import_module("reviewbot.webapp")

    def test_webhook_rejects_bad_signature(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp()
        client = TestClient(webapp.app)
        body = json.dumps(_inline_payload()).encode()

        response = client.post(
            "/webhook",
            content=body,
            headers={
                "X-GitHub-Event": "pull_request_review_comment",
                "X-Hub-Signature-256": "sha256=bad",
            },
        )

        self.assertEqual(response.status_code, 401)

    def test_webhook_accepts_inline_comment_and_dispatches_worker(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp(LLM_API_BASE="https://router.huggingface.co/v1")
        client = TestClient(webapp.app)
        body = json.dumps(_inline_payload()).encode()

        with (
            patch.object(
                webapp._WEBHOOK_REVIEW_POOL,
                "submit",
                side_effect=lambda fn, *args: fn(*args),
            ) as submit,
            patch.object(webapp, "installation_token", return_value="github-token"),
            patch.object(webapp, "GitHubClient") as github_client,
            patch.object(webapp, "run_followup") as run_followup,
        ):
            response = client.post(
                "/webhook",
                content=body,
                headers={
                    "X-GitHub-Event": "pull_request_review_comment",
                    "X-Hub-Signature-256": _signature("webhook-secret", body),
                },
            )

        self.assertEqual(response.status_code, 202)
        submit.assert_called_once()
        run_followup.assert_called_once()
        cfg = run_followup.call_args.args[0]
        gh = run_followup.call_args.args[1]
        req = run_followup.call_args.args[2]
        self.assertEqual(cfg.llm_api_key, "llm-token")
        session_id = uuid.UUID(cfg.llm_billing_session_id)
        self.assertEqual(session_id.version, 4)
        self.assertEqual(session_id.variant, uuid.RFC_4122)
        self.assertEqual(str(session_id), cfg.llm_billing_session_id)
        restored = webapp._load_job_from_store(response.json()["id"])
        self.assertEqual(
            webapp._billing_session_id(restored), cfg.llm_billing_session_id
        )
        self.assertIs(gh, github_client.return_value)
        self.assertEqual(req.owner, "acme")
        self.assertEqual(req.repo, "widgets")
        self.assertEqual(req.number, 42)
        self.assertIsNotNone(req.inline)

    def test_webhook_worker_uses_db_provider_config_for_repo(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp()
        # A provider_config matching the repo should drive the worker's
        # LLM credentials — repo-only match, no logged-in user needed.
        webapp._store.insert_provider_config(
            id="cfg-1",
            provider="anthropic",
            api_key="db-anthropic-key",
            api_base=None,
            default_model="claude-opus-4-6",
            repo_pattern="acme/widgets",
            allowed_users=[],
            allowed_orgs=["acme-org"],
            created_by="admin",
        )
        client = TestClient(webapp.app)
        body = json.dumps(_inline_payload()).encode()

        with (
            patch.object(
                webapp._WEBHOOK_REVIEW_POOL,
                "submit",
                side_effect=lambda fn, *args: fn(*args),
            ),
            patch.object(webapp, "installation_token", return_value="github-token"),
            patch.object(webapp, "GitHubClient"),
            patch.object(webapp, "run_followup") as run_followup,
        ):
            response = client.post(
                "/webhook",
                content=body,
                headers={
                    "X-GitHub-Event": "pull_request_review_comment",
                    "X-Hub-Signature-256": _signature("webhook-secret", body),
                },
            )

        self.assertEqual(response.status_code, 202)
        run_followup.assert_called_once()
        cfg = run_followup.call_args.args[0]
        # DB row wins over the global LLM_API_KEY / base / model.
        self.assertEqual(cfg.llm_api_key, "db-anthropic-key")
        self.assertEqual(cfg.llm_api_base, "https://api.anthropic.com")
        self.assertEqual(cfg.llm_model, "claude-opus-4-6")

    def _seed_task_write_config(self, webapp) -> None:
        webapp._store.insert_provider_config(
            id="cfg-task",
            provider="anthropic",
            api_key="db-anthropic-key",
            api_base=None,
            default_model="claude-opus-4-6",
            repo_pattern="acme/widgets",
            allowed_users=[],
            allowed_orgs=["acme-org"],
            created_by="admin",
            task_write_enabled=True,
        )

    def _post_comment(self, webapp, payload: dict):
        client = TestClient(webapp.app)
        body = json.dumps(payload).encode()
        return client.post(
            "/webhook",
            content=body,
            headers={
                "X-GitHub-Event": "issue_comment",
                "X-Hub-Signature-256": _signature("webhook-secret", body),
            },
        )

    def test_comment_on_serge_pr_dispatches_revision_task(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp(TASK_API_ENABLED="1")
        self._seed_task_write_config(webapp)

        with (
            patch.object(webapp, "_lookup_pr_head_ref", return_value="serge/fix-42"),
            patch.object(webapp._TASK_POOL, "submit") as task_submit,
            patch.object(webapp._WEBHOOK_REVIEW_POOL, "submit") as review_submit,
        ):
            response = self._post_comment(webapp, _issue_comment_payload())

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json().get("kind"), "task")
        review_submit.assert_not_called()
        task_submit.assert_called_once()
        task_req = task_submit.call_args.args[3]
        self.assertEqual(task_req.mode, "existing_pr")
        self.assertEqual(task_req.pr_number, 42)
        self.assertEqual(
            task_req.instruction, "the quality gate is red, fix the patch"
        )
        # A maintainer revision has no failure group, so the GPU verify gate
        # (which would find no node-ids and revert the commit) must be off.
        self.assertFalse(task_req.gpu_verify)

    def test_comment_revision_acks_with_eyes_reaction(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp(TASK_API_ENABLED="1")
        self._seed_task_write_config(webapp)

        with (
            patch.object(webapp, "_lookup_pr_head_ref", return_value="serge/fix-42"),
            patch.object(webapp._TASK_POOL, "submit"),
            patch.object(webapp, "installation_token", return_value="gh-token"),
            patch.object(webapp, "GitHubClient") as github_client,
        ):
            response = self._post_comment(webapp, _issue_comment_payload())

        self.assertEqual(response.status_code, 202)
        github_client.return_value.add_reaction_to_issue_comment.assert_called_once_with(
            "acme", "widgets", 9001, "eyes"
        )

    def _comment_task_job(self, webapp, status: str, error: str = ""):
        job = webapp.Job(
            id="job-x",
            user="maintainer",
            target_owner="acme",
            target_repo="widgets",
            target_number=42,
            trigger_comment="fix the patch",
            llm_provider="hf",
            llm_api_base="https://router.huggingface.co/v1",
            llm_model="m",
            created_at=1.0,
            llm_api_key="k",
            source="webhook",
            kind="task",
            task_spec={"source": "comment", "actor": "maintainer", "comment_id": 9001},
        )
        job.status = status
        job.error = error
        req = webapp.TaskRequest(
            owner="acme",
            repo="widgets",
            base_ref="main",
            instruction="fix the patch",
            context="",
            mode="existing_pr",
            pr_number=42,
        )
        return job, req

    def test_comment_revision_outcome_posts_on_publish(self) -> None:
        webapp = self._import_webapp()
        job, req = self._comment_task_job(webapp, status="published")
        with (
            patch.object(webapp, "installation_id_for_repo", return_value=7),
            patch.object(webapp, "installation_token", return_value="gh-token"),
            patch.object(webapp, "GitHubClient") as github_client,
        ):
            webapp._post_comment_revision_outcome(req, job)
        github_client.return_value.post_issue_comment.assert_called_once()
        owner, repo, number, body = (
            github_client.return_value.post_issue_comment.call_args.args
        )
        self.assertEqual((owner, repo, number), ("acme", "widgets", 42))
        self.assertIn("Pushed a revision", body)
        # Reads as a reply to the original ask: mention + link + quote.
        self.assertIn("@maintainer", body)
        self.assertIn("#issuecomment-9001", body)
        self.assertIn("> fix the patch", body)

    def test_comment_revision_outcome_posts_reason_on_error(self) -> None:
        webapp = self._import_webapp()
        job, req = self._comment_task_job(
            webapp, status="error", error="follow-up loop cap reached"
        )
        with (
            patch.object(webapp, "installation_id_for_repo", return_value=7),
            patch.object(webapp, "installation_token", return_value="gh-token"),
            patch.object(webapp, "GitHubClient") as github_client,
        ):
            webapp._post_comment_revision_outcome(req, job)
        _, _, _, body = github_client.return_value.post_issue_comment.call_args.args
        self.assertIn("could not revise", body)
        self.assertIn("follow-up loop cap reached", body)

    def test_comment_revision_outcome_noop_for_oidc_task(self) -> None:
        webapp = self._import_webapp()
        job, req = self._comment_task_job(webapp, status="published")
        # An OIDC /tasks job (source="task") must not get a PR comment.
        job.source = "task"
        job.task_spec = {}
        with (
            patch.object(webapp, "installation_id_for_repo", return_value=7),
            patch.object(webapp, "installation_token", return_value="gh-token"),
            patch.object(webapp, "GitHubClient") as github_client,
        ):
            webapp._post_comment_revision_outcome(req, job)
        github_client.return_value.post_issue_comment.assert_not_called()

    def test_comment_on_human_pr_stays_a_review(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp(TASK_API_ENABLED="1")
        self._seed_task_write_config(webapp)

        with (
            patch.object(webapp, "_lookup_pr_head_ref", return_value="fix-my-thing"),
            patch.object(webapp._TASK_POOL, "submit") as task_submit,
            patch.object(webapp._WEBHOOK_REVIEW_POOL, "submit") as review_submit,
        ):
            response = self._post_comment(webapp, _issue_comment_payload())

        self.assertEqual(response.status_code, 202)
        task_submit.assert_not_called()
        review_submit.assert_called_once()

    def test_comment_revision_disabled_stays_a_review(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp(
            TASK_API_ENABLED="1", TASK_COMMENT_REVISION="0"
        )
        self._seed_task_write_config(webapp)

        with (
            patch.object(webapp, "_lookup_pr_head_ref", return_value="serge/fix-42") as lookup,
            patch.object(webapp._TASK_POOL, "submit") as task_submit,
            patch.object(webapp._WEBHOOK_REVIEW_POOL, "submit") as review_submit,
        ):
            response = self._post_comment(webapp, _issue_comment_payload())

        self.assertEqual(response.status_code, 202)
        lookup.assert_not_called()
        task_submit.assert_not_called()
        review_submit.assert_called_once()

    def test_bare_mention_on_serge_pr_stays_a_review(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp(TASK_API_ENABLED="1")
        self._seed_task_write_config(webapp)

        with (
            patch.object(webapp, "_lookup_pr_head_ref", return_value="serge/fix-42"),
            patch.object(webapp._TASK_POOL, "submit") as task_submit,
            patch.object(webapp._WEBHOOK_REVIEW_POOL, "submit") as review_submit,
        ):
            response = self._post_comment(
                webapp, _issue_comment_payload(body="@askserge")
            )

        self.assertEqual(response.status_code, 202)
        task_submit.assert_not_called()
        review_submit.assert_called_once()

    def test_comment_revision_without_write_optin_stays_a_review(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        # TASK_API_ENABLED on, serge-owned head, but no provider_config opts the
        # repo into the write flow -> fall back to a read-only review.
        webapp = self._import_webapp(TASK_API_ENABLED="1")

        with (
            patch.object(webapp, "_lookup_pr_head_ref", return_value="serge/fix-42"),
            patch.object(webapp._TASK_POOL, "submit") as task_submit,
            patch.object(webapp._WEBHOOK_REVIEW_POOL, "submit") as review_submit,
        ):
            response = self._post_comment(webapp, _issue_comment_payload())

        self.assertEqual(response.status_code, 202)
        task_submit.assert_not_called()
        review_submit.assert_called_once()

    def test_auto_published_webhook_posts_unparseable_failure_to_pr(self) -> None:
        webapp = self._import_webapp()
        job = webapp.Job(
            id="job-1",
            user="reviewer",
            target_owner="acme",
            target_repo="widgets",
            target_number=42,
            trigger_comment="@askserge please review",
            llm_provider="hf",
            llm_api_base="https://router.huggingface.co/v1",
            llm_model="moonshotai/Kimi-K2.6",
            created_at=1.0,
            llm_api_key="llm-token",
            source="webhook",
        )
        req = webapp.ReviewRequest(
            owner="acme",
            repo="widgets",
            number=42,
            trigger_comment_id=123,
            trigger_comment_body="@askserge please review",
            commenter="reviewer",
        )
        err = webapp._UnparseableLLMOutput(
            "partial model output",
            "length",
            "13 LLM turns · 12 tool calls · 234.9s · 164024 in / 51215 out tokens",
        )
        gh = Mock()

        with (
            patch.object(webapp, "_bool_env_safe", return_value=True),
            patch.object(webapp, "prepare_review", side_effect=err),
        ):
            webapp._execute_review(
                job, webapp.cfg, gh, "github-token", req, auto_publish=True
            )

        self.assertEqual(job.status, "error")
        gh.post_issue_comment.assert_called_once()
        owner, repo, number, body = gh.post_issue_comment.call_args.args
        self.assertEqual((owner, repo, number), ("acme", "widgets", 42))
        self.assertIn("Serge review failed", body)
        self.assertIn("LLM response was truncated", body)
        self.assertIn("partial model output", body)


class HfModelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        sys.modules.pop("reviewbot.webapp", None)

    def _import_webapp(self):
        env = {
            "DEV_NO_AUTH": "1",
            "GITHUB_APP_ID": "123",
            "GITHUB_PRIVATE_KEY": "dummy-private-key",
            "GITHUB_WEBHOOK_SECRET": "webhook-secret",
            "LLM_API_KEY": "llm-token",
            "WEB_STORE_PATH": os.path.join(self.tmpdir, "jobs.db"),
            "WEB_CLONE_CACHE_DIR": os.path.join(self.tmpdir, "clones"),
        }
        with patch.dict(os.environ, env, clear=True):
            return importlib.import_module("reviewbot.webapp")

    def test_parser_keeps_only_live_tool_capable_models_sorted(self) -> None:
        webapp = self._import_webapp()
        payload = {
            "data": [
                {
                    "id": "zeta/Tooler",
                    "providers": [{"status": "live", "supports_tools": True}],
                },
                {
                    "id": "alpha/Tooler",
                    "providers": [
                        {"status": "error", "supports_tools": True},
                        {"status": "live", "supports_tools": True},
                    ],
                },
                {
                    # No tool support anywhere — dropped.
                    "id": "beta/NoTools",
                    "providers": [{"status": "live", "supports_tools": False}],
                },
                {
                    # Tool support but not live — dropped.
                    "id": "gamma/Staging",
                    "providers": [{"status": "staging", "supports_tools": True}],
                },
                {"id": "", "providers": [{"status": "live", "supports_tools": True}]},
            ]
        }
        self.assertEqual(
            webapp._tool_capable_hf_models(payload),
            ["alpha/Tooler", "zeta/Tooler"],
        )

    def test_parser_tolerates_garbage(self) -> None:
        webapp = self._import_webapp()
        self.assertEqual(webapp._tool_capable_hf_models({}), [])
        self.assertEqual(webapp._tool_capable_hf_models({"data": "nope"}), [])
        self.assertEqual(webapp._tool_capable_hf_models("nope"), [])

    def test_endpoint_returns_cached_models(self) -> None:
        if TestClient is None:
            self.skipTest("fastapi is not installed")
        webapp = self._import_webapp()
        # Seed the in-process cache so the endpoint serves it without
        # touching the network.
        webapp._hf_models_cache["models"] = ["Qwen/Qwen3", "meta-llama/Llama-4"]
        webapp._hf_models_cache["fetched_at"] = webapp.time.monotonic()
        client = TestClient(webapp.app)
        response = client.get("/llm-options/hf-models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["models"], ["Qwen/Qwen3", "meta-llama/Llama-4"]
        )

    def test_empty_fetch_result_is_cached(self) -> None:
        import asyncio

        webapp = self._import_webapp()
        # Start from "never fetched" so the first call hits the network.
        webapp._hf_models_cache["models"] = []
        webapp._hf_models_cache["fetched_at"] = 0.0

        get_calls: list[str] = []

        class _Resp:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict:
                # A valid response with no tool-capable models.
                return {"data": []}

        class _Client:
            def __init__(self, *a, **k) -> None:
                pass

            async def __aenter__(self) -> "_Client":
                return self

            async def __aexit__(self, *a) -> bool:
                return False

            async def get(self, url: str) -> "_Resp":
                get_calls.append(url)
                return _Resp()

        with patch.object(webapp.httpx, "AsyncClient", _Client):
            first = asyncio.run(webapp._fetch_hf_router_models())
            second = asyncio.run(webapp._fetch_hf_router_models())

        self.assertEqual(first, [])
        self.assertEqual(second, [])
        # The empty-but-valid result is cached, so the second call is served
        # from cache rather than re-hitting the router.
        self.assertEqual(len(get_calls), 1)


if __name__ == "__main__":
    unittest.main()
