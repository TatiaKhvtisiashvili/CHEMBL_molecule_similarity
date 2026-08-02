# Shared Airflow default_args, including the failure-notification callback.

from datetime import timedelta

import pendulum

from notifications.alerts import notify_failure

DEFAULT_ARGS = {
    "owner": "de_school",
    "depends_on_past": False,
    "email_on_failure": False,  # handled by notify_failure instead
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "on_failure_callback": notify_failure,
    "execution_timeout": timedelta(hours=6),
}

START_DATE = pendulum.datetime(2026, 1, 1, tz="UTC")
