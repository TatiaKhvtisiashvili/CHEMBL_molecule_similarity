# Failure notification infrastructure (Airflow requirement).

# Wired into every DAG via default_args['on_failure_callback'].
# The webhook URL is read from an Airflow Variable, never hardcoded.
# Sends Microsoft Teams Adaptive Card payloads via a Power Automate Workflows webhook.
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Image shown next to the failure title. Must be a public https:// URL that Teams
# can fetch without auth (png/jpg/gif, ideally < 1 MB). Set to None for no image.
ALERT_IMAGE_URL = "https://media1.tenor.com/m/2CJJSUzqnPMAAAAd/sad.gif"

# Rendered width of the image. Pixel strings ("80px", "160px") give exact control;
# swap the Image "width" key for "size" (Small/Medium/Large/Stretch) for auto-scaling.
ALERT_IMAGE_WIDTH = "120px"

ALERT_AUTHOR = "Tatia Khvtisiashvili"

# Card headline for a task failure.
ALERT_TITLE = "Alas, the task has failed( ꩜ ᯅ ꩜;)"


def _post_to_teams(
    webhook_url: str,
    title: str,
    text: str,
    image_url: str | None = ALERT_IMAGE_URL,
) -> None:
    """POST an Adaptive Card. Power Automate Workflows webhooks (the modern Teams
    integration) expect this format; the legacy MessageCard format is not accepted."""
    import requests

    title_block = {
        "type": "TextBlock",
        "text": title,
        "weight": "Bolder",
        "size": "Large",
        "color": "Accent",
        "wrap": True,
    }
    text_block = {"type": "TextBlock", "text": text, "wrap": True}
    author_block = {
        "type": "TextBlock",
        "text": f"— {ALERT_AUTHOR}",
        "size": "Small",
        "isSubtle": True,
        "horizontalAlignment": "Right",
        "wrap": True,
    }

    if image_url:
        # Title across the top, then details on the left with the image beside them.
        body = [
            title_block,
            {
                "type": "ColumnSet",
                "columns": [
                    {
                        "type": "Column",
                        "width": "stretch",
                        "items": [text_block],
                    },
                    {
                        "type": "Column",
                        "width": "auto",
                        "verticalContentAlignment": "Center",
                        "items": [
                            {
                                "type": "Image",
                                "url": image_url,
                                "width": ALERT_IMAGE_WIDTH,
                                "altText": "Task failed",
                            }
                        ],
                    },
                ],
            },
            author_block,
        ]
    else:
        body = [title_block, text_block, author_block]

    payload = {
        "type": "message",
        "attachments": [
            {
                "contentType": "application/vnd.microsoft.card.adaptive",
                "content": {
                    "type": "AdaptiveCard",
                    "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                    "version": "1.2",
                    "body": body,
                },
            }
        ],
    }
    resp = requests.post(webhook_url, json=payload, timeout=60)
    resp.raise_for_status()


def slack_alert(context) -> None:
    # Post a failure message to Teams. Falls back to logging if no webhook is set.
    from airflow.models import Variable

    try:
        webhook_url = Variable.get("slack_webhook_url", default_var=None)
    except Exception:
        webhook_url = None

    ti = context.get("task_instance")
    dag_id = context.get("dag").dag_id if context.get("dag") else "unknown"
    exception = context.get("exception")
    log_url = getattr(ti, "log_url", "n/a")

    text = (
        f"DAG: {dag_id}  \n"
        f"Task: {getattr(ti, 'task_id', 'unknown')}  \n"
        f"Run: {context.get('run_id', 'unknown')}  \n"
        f"Exception: {exception}  \n"
        f"Log: {log_url}"
    )

    if not webhook_url:
        logger.error("ALERT (no webhook configured): %s", text)
        return

    try:
        _post_to_teams(webhook_url, ALERT_TITLE, text)
        logger.info("Failure alert sent for %s.%s", dag_id, getattr(ti, "task_id", "?"))
    except Exception as exc:  # never let alerting failure mask the real error
        logger.error("Failed to send Teams alert: %s", exc)


def notify_failure(context) -> None:
    # Combined failure callback used by all DAGs.
    slack_alert(context)
