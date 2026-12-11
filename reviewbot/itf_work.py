"""Relay the nightly triage's Fix failures entries to the dashboard.

The integration-failure triage runs in GitHub Actions and holds no dashboard
credential. It sends its GitHub OIDC token (audience ``serge``, the one it
dispatches tasks with) to ``POST /dashboard/itf-work``; serge accepts only a
token minted by the transformers-ci triage workflow called from
``huggingface/transformers``, checks the body's shape, and forwards it to the
exporter's ``/project-health/agent-work`` with the dashboard service token.
The exporter validates the body again and always records the worker as serge.
"""

import re

import requests

REPOSITORY = "huggingface/transformers"
JOB_WORKFLOW = (
    "huggingface/transformers-ci/.github/workflows/integration-failure-triage.yml@"
)
MAX_TESTS = 100
_NODEID = re.compile(r"tests/[\w./-]+\.py(::[\w\[\]().,:=+/ -]+)?")


def verified_work(claims, body):
    if claims.repository != REPOSITORY or not str(
        claims.raw.get("job_workflow_ref", "")
    ).startswith(JOB_WORKFLOW):
        raise PermissionError("workflow_not_allowed")
    if not isinstance(body, dict) or not set(body) <= {
        "action",
        "tests",
        "url",
        "number",
    }:
        raise ValueError("invalid_body")
    if body.get("action") not in ("start", "stop"):
        raise ValueError("invalid_action")
    tests = body.get("tests")
    if (
        not isinstance(tests, list)
        or not 0 < len(tests) <= MAX_TESTS
        or not all(
            isinstance(t, str) and len(t) <= 500 and _NODEID.fullmatch(t) for t in tests
        )
    ):
        raise ValueError("invalid_tests")
    if "url" in body and not isinstance(body["url"], str):
        raise ValueError("invalid_url")
    if body.get("number") is not None and type(body["number"]) is not int:
        raise ValueError("invalid_number")
    return body


def relay(url, token, payload):
    result = requests.post(
        url,
        json=payload,
        headers={"Authorization": "Bearer " + token},
        timeout=10,
        allow_redirects=False,
    )
    if result.status_code != 200:
        raise ValueError(f"dashboard_answered_{result.status_code}")
    return result.json()
