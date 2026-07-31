"""Tests for the failure-notification infrastructure.

Alerting is the one component whose correctness a successful pipeline run can
never demonstrate, so the behaviour is pinned here: the card carries what an
on-call reader needs, a missing webhook degrades to a log line instead of an
exception, and a broken webhook can never mask the failure that triggered it.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("airflow", reason="Airflow is only installed inside the container image")

from notifications import alerts  # noqa: E402  (must follow the importorskip)


def _context(exception=RuntimeError("boom")):
    task_instance = MagicMock()
    task_instance.task_id = "build_top10"
    task_instance.log_url = "http://localhost:8080/log?task_id=build_top10"
    dag = MagicMock()
    dag.dag_id = "build_top10_dag"
    return {
        "task_instance": task_instance,
        "dag": dag,
        "run_id": "manual__2026-07-30T15:23:32",
        "exception": exception,
    }


def _posted_card(post):
    return post.call_args.kwargs["json"]["attachments"][0]["content"]


def _card_text(card):
    """Every TextBlock in the card, including nested column contents."""
    found = []
    for block in card["body"]:
        if block["type"] == "TextBlock":
            found.append(block["text"])
        elif block["type"] == "ColumnSet":
            for column in block["columns"]:
                found.extend(i["text"] for i in column["items"] if i["type"] == "TextBlock")
    return "\n".join(found)


def test_no_webhook_logs_instead_of_raising(caplog):
    with patch("airflow.models.Variable.get", return_value=None), patch("requests.post") as post:
        alerts.slack_alert(_context())
    post.assert_not_called()
    assert "no webhook configured" in caplog.text
    assert "build_top10" in caplog.text  # the detail still reaches the log


def test_posts_an_adaptive_card_to_the_webhook():
    with patch("airflow.models.Variable.get", return_value="https://hook.example/x"), \
            patch("requests.post") as post:
        alerts.slack_alert(_context())

    post.assert_called_once()
    assert post.call_args.args[0] == "https://hook.example/x"
    payload = post.call_args.kwargs["json"]
    # Power Automate Workflows webhooks require this envelope; the legacy
    # MessageCard format is rejected.
    assert payload["type"] == "message"
    assert payload["attachments"][0]["contentType"] == "application/vnd.microsoft.card.adaptive"
    assert payload["attachments"][0]["content"]["type"] == "AdaptiveCard"


def test_card_carries_the_context_needed_to_triage():
    with patch("airflow.models.Variable.get", return_value="https://hook.example/x"), \
            patch("requests.post") as post:
        alerts.slack_alert(_context())

    text = _card_text(_posted_card(post))
    # Which DAG, which task, which run, and why, enough to open the right log
    # without going to the UI first.
    for expected in ("build_top10_dag", "build_top10", "manual__2026-07-30T15:23:32", "boom"):
        assert expected in text, expected

    # A MagicMock leaking into the payload would make requests raise at send time,
    # inside the failure handler, where it is hardest to notice.
    json.dumps(post.call_args.kwargs["json"])


def test_a_broken_webhook_does_not_mask_the_original_failure(caplog):
    with patch("airflow.models.Variable.get", return_value="https://hook.example/x"), \
            patch("requests.post", side_effect=ConnectionError("webhook down")):
        alerts.slack_alert(_context())  # must not raise
    assert "Failed to send Teams alert" in caplog.text


def test_unreadable_variable_falls_back_to_logging(caplog):
    # Variable.get hits the metadata DB, which may be unreachable at the exact
    # moment things are failing.
    with patch("airflow.models.Variable.get", side_effect=RuntimeError("no db")), \
            patch("requests.post") as post:
        alerts.slack_alert(_context())
    post.assert_not_called()
    assert "no webhook configured" in caplog.text
