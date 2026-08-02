r"""DAG 1/5: Ingest the four required ChEMBL tables into the bronze layer.

Endpoint mapping (see src/chembl_client.py for the verification note):

    chembl_id_lookup    -> GET /chembl_id_lookup.json
    molecule_dictionary -\
    compound_properties -- one GET /molecule.json, split into three tables
    compound_structures -/

Chain: ingest -> fingerprints -> similarity -> top10 -> mart

INGEST STRATEGY (fast and memory-safe on full ChEMBL):

Fetching is done by src/chembl_async.py, which pulls many pages concurrently
(bounded by a semaphore + rate limiter) and pushes them through a bounded
queue. This DAG supplies a `handle_batch` callback per resource that inserts
the batch into bronze. Because the queue applies back-pressure, peak memory
is a few pages, never the whole dataset.

Set CHEMBL_MAX_CONCURRENCY / CHEMBL_RATE_LIMIT to trade speed vs. politeness.
The synchronous client (src/chembl_client.py) remains available as a fallback.

INSERTS use src/db_utils.bulk_upsert (psycopg2 execute_values: one round trip
per ~1000 rows) rather than Airflow's hook.insert_rows(), which defaults to
one INSERT per row. On full ChEMBL (~2.9M molecules + ~5.5M id_lookup rows)
that row-by-row path was the entire multi-hour cost of this DAG.

RESUME: each ingest task keeps one psycopg2 connection open across all its
batches (instead of insert_rows opening a fresh one per batch) and records a
checkpoint after every durable flush via src/db_utils.set_checkpoint. If the
task is retried after a transient ChEMBL error, it resumes from that offset
instead of re-fetching and re-inserting everything from scratch.
"""

from __future__ import annotations

import logging

from airflow.decorators import dag, task
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

from dags.default_args import DEFAULT_ARGS, START_DATE
from src.chembl_async import ingest_resource_async
from src.chembl_client import ID_LOOKUP_FIELDS, MOLECULE_FIELDS, split_molecule_record
from src.db_utils import bulk_upsert, get_checkpoint, set_checkpoint

logger = logging.getLogger(__name__)

SQL_DIR = "/opt/airflow/sql"
INGEST_BUFFER = 5000  # records held before each flush to Postgres


@dag(
    dag_id="ingest_chembl_dag",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,
    tags=["de-school", "step:1", "layer:bronze"],
    doc_md=__doc__,
)
def ingest_chembl_dag():

    @task
    def create_bronze_tables() -> None:
        # Bronze DDL only. The silver INSERT..SELECT runs after bronze is loaded.
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        with open(f"{SQL_DIR}/01_bronze_ddl.sql") as fh:
            hook.run(fh.read())

    @task
    def ingest_chembl_id_lookup() -> int:
        # Table 1/4: direct endpoint, fetched concurrently and inserted in batches.
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        conn = hook.get_conn()  # one connection reused for every batch + checkpoint in this task
        try:
            start_offset = get_checkpoint(conn, "chembl_id_lookup")

            def handle_batch(records: list[dict], part: int) -> None:
                rows = [
                    (
                        r.get("chembl_id"), r.get("entity_type"), r.get("entity_id"),
                        r.get("status"), r.get("last_active"),
                    )
                    for r in records
                    if r.get("chembl_id")
                ]
                bulk_upsert(
                    conn,
                    "bronze.chembl_id_lookup",
                    ["chembl_id", "entity_type", "entity_id", "status", "last_active"],
                    rows,
                    conflict_col="chembl_id",
                )
                logger.info("chembl_id_lookup part %d: %d rows", part, len(rows))

            def on_checkpoint(offset: int) -> None:
                set_checkpoint(conn, "chembl_id_lookup", offset)

            total = ingest_resource_async(
                "chembl_id_lookup", ID_LOOKUP_FIELDS, handle_batch,
                buffer_size=INGEST_BUFFER, start_offset=start_offset, on_checkpoint=on_checkpoint,
            )
            logger.info("Ingested %d chembl_id_lookup rows", total)
            return total
        finally:
            conn.close()

    @task
    def ingest_molecules() -> int:
        # Tables 2-4/4: one endpoint split into three bronze tables per batch.
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        conn = hook.get_conn()  # one connection reused for every batch + checkpoint in this task
        try:
            start_offset = get_checkpoint(conn, "molecule")

            def handle_batch(records: list[dict], part: int) -> None:
                md_rows, cp_rows, cs_rows = [], [], []
                for record in records:
                    md, cp, cs = split_molecule_record(record)
                    if not md["chembl_id"]:
                        continue
                    md_rows.append(tuple(md.values()))
                    cp_rows.append(tuple(cp.values()))
                    # A compound_structures row lands whenever the source has a
                    # molecule_structures object, mirroring which molecules the
                    # real table holds a row for. Dropping the ones whose SMILES
                    # is unusable is silver's job, not bronze's, bronze mirrors
                    # the source, business rules live one layer up.
                    if record.get("molecule_structures"):
                        cs_rows.append(tuple(cs.values()))

                bulk_upsert(
                    conn,
                    "bronze.molecule_dictionary",
                    ["chembl_id", "molecule_type", "pref_name", "max_phase", "structure_type", "chirality"],
                    md_rows,
                    conflict_col="chembl_id",
                )
                bulk_upsert(
                    conn,
                    "bronze.compound_properties",
                    [
                        "chembl_id", "mw_freebase", "alogp", "psa", "cx_logp",
                        "molecular_species", "full_mwt", "aromatic_rings", "heavy_atoms",
                    ],
                    cp_rows,
                    conflict_col="chembl_id",
                )
                bulk_upsert(
                    conn,
                    "bronze.compound_structures",
                    ["chembl_id", "canonical_smiles", "standard_inchi", "standard_inchi_key"],
                    cs_rows,
                    conflict_col="chembl_id",
                )
                logger.info("molecule part %d: %d rows (%d with structures)", part, len(md_rows), len(cs_rows))

            def on_checkpoint(offset: int) -> None:
                set_checkpoint(conn, "molecule", offset)

            total = ingest_resource_async(
                "molecule", MOLECULE_FIELDS, handle_batch,
                buffer_size=INGEST_BUFFER, start_offset=start_offset, on_checkpoint=on_checkpoint,
            )
            logger.info("Ingested %d molecules", total)
            return total
        finally:
            conn.close()

    @task
    def build_silver_layer() -> None:
        # Silver: typed, deduplicated molecules that have a parseable structure.
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        with open(f"{SQL_DIR}/02_silver_ddl.sql") as fh:
            hook.run(fh.read())

    @task
    def validate_bronze() -> None:
        # Fail loudly (firing the alert) rather than passing an empty silver layer downstream.
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        count = hook.get_first("SELECT COUNT(*) FROM silver.molecule")[0]
        if count == 0:
            raise ValueError("silver.molecule is empty after ingestion")
        logger.info("Validation passed: %d molecules in silver layer", count)

    trigger_next = TriggerDagRunOperator(
        task_id="trigger_fingerprints",
        trigger_dag_id="compute_fingerprints_dag",
        wait_for_completion=False,
    )

    created = create_bronze_tables()
    lookup = ingest_chembl_id_lookup()
    molecules = ingest_molecules()
    silver = build_silver_layer()

    created >> [lookup, molecules] >> silver >> validate_bronze() >> trigger_next


ingest_chembl_dag()
