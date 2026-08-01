"""Structural tests for the Airflow DAGs.

Unit tests cover ``src/`` because that is where the logic lives, but they cannot
catch a typo in a DAG file, a bad import, an accidental cycle, or a DAG that
quietly lost its failure alert, those only surface when Airflow parses the
folder, which in a normal run means at the moment you need the pipeline to work.
Parsing the folder here makes that a test.

Each check loops over the DAGs rather than being parametrized per DAG: the
assertion is the same one either way, and the failure message names the offending
dag_id, so splitting it into six near-identical cases only inflates the count.

Skipped when Airflow isn't importable, so the suite still runs on a host
virtualenv that only has the pipeline's own dependencies (README option C).
"""

import os

import pytest

pytest.importorskip("airflow", reason="Airflow is only installed inside the container image")

from airflow.models import DagBag  # noqa: E402  (must follow the importorskip)

DAGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dags")

# The five pipeline stages, in the order they trigger each other.
PIPELINE_DAGS = [
    "ingest_chembl_dag",
    "compute_fingerprints_dag",
    "compute_similarity_dag",
    "build_top10_dag",
    "load_mart_dag",
]
# Plus the notification smoke test, which is deliberately kept.
ALL_DAGS = PIPELINE_DAGS + ["test_alert_dag"]


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=DAGS_DIR, include_examples=False)


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}, f"DAG files failed to import: {dagbag.import_errors}"


def test_every_expected_dag_is_present(dagbag):
    assert sorted(dagbag.dag_ids) == sorted(ALL_DAGS)


def test_every_task_alerts_on_failure(dagbag):
    # The notification requirement is only met if it is wired to every task, a
    # single task without the callback fails silently in the exact situation the
    # alert exists for.
    for dag_id in ALL_DAGS:
        dag = dagbag.get_dag(dag_id)
        assert dag.tasks, f"{dag_id} has no tasks"
        for task in dag.tasks:
            assert task.on_failure_callback, f"{dag_id}.{task.task_id} has no on_failure_callback"


def test_pipeline_dags_do_not_run_concurrently_with_themselves(dagbag):
    # Every stage prunes its own S3 prefix before writing, so two overlapping
    # runs of the same DAG would delete each other's output.
    for dag_id in PIPELINE_DAGS:
        assert dagbag.get_dag(dag_id).max_active_runs == 1, f"{dag_id} allows concurrent runs"


def test_only_the_first_dag_is_scheduled(dagbag):
    # The chain is triggered, not scheduled: ingest runs on a timer and each
    # stage triggers the next, so the pipeline is a scheduled pipeline rather
    # than five DAGs that each have to be started by hand.
    assert dagbag.get_dag("ingest_chembl_dag").schedule_interval is not None
    for dag_id in PIPELINE_DAGS[1:]:
        assert dagbag.get_dag(dag_id).schedule_interval is None, f"{dag_id} should be trigger-driven"


def test_each_stage_triggers_the_next(dagbag):
    for dag_id, expected_trigger in zip(PIPELINE_DAGS, PIPELINE_DAGS[1:]):
        triggered = {
            task.trigger_dag_id
            for task in dagbag.get_dag(dag_id).tasks
            if hasattr(task, "trigger_dag_id")
        }
        assert expected_trigger in triggered, f"{dag_id} does not trigger {expected_trigger}"


def test_no_dag_has_a_cycle(dagbag):
    from airflow.utils.dag_cycle_tester import check_cycle

    for dag_id in ALL_DAGS:
        check_cycle(dagbag.get_dag(dag_id))  # raises if a cycle exists
