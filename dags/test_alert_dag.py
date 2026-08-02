"""Smoke test for the failure-notification infrastructure.

Kept deliberately, not left over from development. Alerting is the one piece of
the pipeline whose correctness cannot be observed from a successful run: the
webhook is only exercised when something breaks, and by then it is too late to
find out the URL was wrong. Triggering this DAG proves the whole path end to
end, on_failure_callback -> Airflow Variable -> Teams webhook -> card, in
about two seconds, against the same notify_failure the five pipeline DAGs use.

retries=0 so the callback fires immediately rather than after the retry delay
the pipeline DAGs use.
"""

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator

from notifications.alerts import notify_failure


def boom():
    raise ValueError("this is a test alert")


with DAG(
    dag_id="test_alert_dag",
    description="Fails on purpose to verify the failure webhook is wired up",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    default_args={"retries": 0, "on_failure_callback": notify_failure},
    tags=["de-school", "notifications", "smoke-test"],
) as dag:
    PythonOperator(task_id="always_fails", python_callable=boom)
