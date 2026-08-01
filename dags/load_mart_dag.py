"""DAG 5/5: Load the data mart and create all views.

dim_molecule holds only the molecules the fact table references, so its
properties are fetched by id rather than by scanning silver. The final task
re-checks the correctness invariants against the loaded mart and fails the run
firing the alert if any of them no longer hold.
"""

from __future__ import annotations

import logging

import pandas as pd
from airflow.decorators import dag, task
from airflow.providers.postgres.hooks.postgres import PostgresHook

from dags.default_args import DEFAULT_ARGS, START_DATE
from src import config
from src.legacy_backfill import backfill_dim_molecule, read_legacy_properties
from src.mart_loader import (
    DIM_COLUMNS,
    build_dim_molecule,
    build_fact_similarity,
    load_to_postgres,
)
from src.pivot_view import create_pivot_view
from src.s3_utils import key_exists, read_json, read_parquet

logger = logging.getLogger(__name__)


@dag(
    dag_id="load_mart_dag",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["de-school", "step:6-8", "layer:gold"],
    doc_md=__doc__,
)
def load_mart_dag():

    @task
    def create_mart_schema() -> None:
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        with open("/opt/airflow/sql/03_gold_ddl.sql") as fh:
            hook.run(fh.read().format(top_n=config.TOP_N))

    @task
    def load_mart() -> int:
        top10 = read_parquet(config.S3_BUCKET, f"{config.S3_PREFIX}/top10/top10.parquet")

        # Fetch properties ONLY for the molecules the fact table references.
        # dim_molecule is required to contain exactly those (spec 6a), so the
        # rest were always discarded but reading the whole silver layer to do
        # it cost gigabytes: psycopg2 returns NUMERIC as Python Decimal, and
        # seven such columns across ~2.9M rows is ~20M objects, enough to get
        # this task OOM-killed (exit -9). Casting to float8 keeps the few
        # thousand rows we do want as native floats rather than Decimals.
        referenced = pd.unique(
            pd.concat([top10["source_chembl_id"], top10["target_chembl_id"]])
        ).tolist()

        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        conn = hook.get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT chembl_id, molecule_type,
                              mw_freebase::float8, alogp::float8, psa::float8, cx_logp::float8,
                              molecular_species, full_mwt::float8, aromatic_rings, heavy_atoms
                       FROM silver.molecule
                       WHERE chembl_id = ANY(%s)""",
                    (referenced,),
                )
                props = pd.DataFrame(cur.fetchall(), columns=DIM_COLUMNS)
            logger.info("Fetched %d property rows for %d referenced molecules", len(props), len(referenced))

            dim = build_dim_molecule(top10, props)
            fact = build_fact_similarity(top10, dim)
            load_to_postgres(dim, fact, conn)
        finally:
            conn.close()
        return len(fact)

    @task
    def backfill_legacy_properties() -> int:
        """Optional: fill cx_logp / molecular_species from an older ChEMBL release.

        Task 6a names both columns; ChEMBL 37 has neither, anywhere in the
        release. They therefore load as NULL, which is the instructor's guidance
        and the default behaviour this task is the opt-in other half of it.

        Absent extract = skip, not fail. The pipeline must not depend on an
        archive file that is nobody's deliverable, so the common path is one HEAD
        request and a log line. See src/legacy_backfill.py and the README section
        "The cx_logp and molecular_species decision".
        """
        if not config.LEGACY_PROPERTIES_KEY:
            logger.info("LEGACY_PROPERTIES_KEY is blank; cx_logp / molecular_species stay NULL")
            return 0

        key = f"{config.S3_PREFIX}/{config.LEGACY_PROPERTIES_KEY}"
        if not key_exists(config.S3_BUCKET, key):
            logger.info(
                "No legacy extract at s3://%s/%s; cx_logp / molecular_species stay NULL "
                "(expected -- ChEMBL 37 does not carry them)",
                config.S3_BUCKET, key,
            )
            return 0

        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        conn = hook.get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT chembl_id FROM gold.dim_molecule")
                referenced = [row[0] for row in cur.fetchall()]
            legacy = read_legacy_properties(config.S3_BUCKET, key, referenced)
            return backfill_dim_molecule(conn, legacy)
        finally:
            conn.close()

    @task
    def create_required_views() -> None:
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        for path in ("/opt/airflow/sql/04_gold_views.sql",):
            with open(path) as fh:
                hook.run(fh.read())

    @task
    def create_dynamic_pivot_view() -> str:
        # Spec 8a: 10 random source molecules -> view generated at runtime.
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        conn = hook.get_conn()
        try:
            sql = create_pivot_view(conn, n=10, seed=0.42)
        finally:
            conn.close()
        return sql

    @task
    def validate_mart() -> None:
        """Gate the run on the correctness invariants, not just on "not empty".

        These are the same checks the README reports under "Correctness
        invariants". Running them here turns a claim that has to be re-verified
        by hand into a task that fails the DAG and fires the alert, which is the
        only version that holds for a run nobody watched.
        """
        expected_sources = len(read_json(config.S3_BUCKET, f"{config.S3_PREFIX}/source_molecules.json"))

        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        dim_n = hook.get_first("SELECT COUNT(*) FROM gold.dim_molecule")[0]
        fact_n = hook.get_first("SELECT COUNT(*) FROM gold.fact_similarity_top10")[0]
        if dim_n == 0 or fact_n == 0:
            raise ValueError(f"Mart is empty (dim={dim_n}, fact={fact_n})")

        # Spec 6a: the dimension holds only molecules the fact table refers to.
        orphans = hook.get_first("""SELECT COUNT(*) FROM gold.dim_molecule d
               WHERE NOT EXISTS (SELECT 1 FROM gold.fact_similarity_top10 f
                                 WHERE f.source_molecule_sk = d.molecule_sk
                                    OR f.target_molecule_sk = d.molecule_sk)""")[0]

        n_sources = hook.get_first(
            "SELECT COUNT(DISTINCT source_molecule_sk) FROM gold.fact_similarity_top10"
        )[0]
        # Spec 5: every source keeps a full top-N.
        short_sources = hook.get_first(
            """SELECT COUNT(*) FROM (
                   SELECT source_molecule_sk FROM gold.fact_similarity_top10
                   GROUP BY source_molecule_sk HAVING COUNT(*) <> %s) s""",
            parameters=(config.TOP_N,),
        )[0]
        # A molecule is never its own neighbour: Tanimoto 1.0 against itself
        # would otherwise take rank 1 for every source.
        self_matches = hook.get_first(
            "SELECT COUNT(*) FROM gold.fact_similarity_top10 WHERE source_molecule_sk = target_molecule_sk"
        )[0]
        # Score must never increase as rank grows.
        rank_violations = hook.get_first(
            """SELECT COUNT(*) FROM (
                   SELECT similarity_score,
                          LAG(similarity_score) OVER (PARTITION BY source_molecule_sk
                                                      ORDER BY rank_in_source) AS prev
                   FROM gold.fact_similarity_top10) y
               WHERE prev IS NOT NULL AND similarity_score > prev"""
        )[0]

        problems = []
        if orphans:
            problems.append(f"{orphans} dim row(s) not referenced by the fact table (spec 6a)")
        if n_sources != expected_sources:
            problems.append(f"{n_sources} source molecules in the mart, expected {expected_sources}")
        if short_sources:
            problems.append(f"{short_sources} source(s) do not have exactly {config.TOP_N} rows (spec 5)")
        if self_matches:
            problems.append(f"{self_matches} row(s) match a molecule with itself")
        if rank_violations:
            problems.append(f"{rank_violations} row(s) break descending score order within a source")
        if problems:
            raise ValueError("Mart validation failed: " + "; ".join(problems))

        flagged = hook.get_first(
            "SELECT COUNT(*) FROM gold.fact_similarity_top10 WHERE has_duplicates_of_last_largest_score"
        )[0]
        logger.info(
            "Mart validated: %d dim rows, %d fact rows across %d sources, %d flagged, 0 orphans",
            dim_n, fact_n, n_sources, flagged,
        )

    schema = create_mart_schema()
    loaded = load_mart()
    backfilled = backfill_legacy_properties()
    views = create_required_views()
    pivot = create_dynamic_pivot_view()
    schema >> loaded >> backfilled >> views >> pivot >> validate_mart()


load_mart_dag()
