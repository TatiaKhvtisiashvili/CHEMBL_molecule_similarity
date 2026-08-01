"""DAG 2/5: Compute Morgan fingerprints (radius=2, nBits=2048) and store them in S3.

Also chooses the 100 source molecules before similarity runs, so
similarity only scores those 100 against all candidates rather than all-vs-all.

The source molecules are sampled from the molecules that produced a
fingerprint, not from silver.molecule, because those two populations are not
the same: RDKit rejects a few SMILES that passed the silver filter. Sampling
rides along on the fingerprint pass via a reservoir (src/sampling.py), so it
costs no extra read and cannot pick a molecule with no fingerprint. Set
SOURCE_MOLECULES_KEY in config to search a supplied list of molecules instead.

PARALLELISM: computing a fingerprint (parse SMILES + Morgan + 2048-bit
ToBitString) is per-molecule CPU work with no I/O to overlap, so on
~2.9M molecules a single-threaded loop leaves every core but one idle for
hours. A ProcessPoolExecutor spreads that work across all available cores,
separate processes rather than threads, since it's not guaranteed RDKit
releases the GIL for the whole call. Each chunk (20k rows) is still fully
computed before the next is read from Postgres, so peak memory stays
bounded to one chunk regardless of pool size.

REQUIRES AIRFLOW__CORE__EXECUTE_TASKS_NEW_PYTHON_INTERPRETER=true (set in
docker-compose.yaml). LocalExecutor otherwise runs this task inside a daemonic
multiprocessing worker, and a daemonic process may not create children, the
pool then fails immediately with "daemonic processes are not allowed to have
children", regardless of FP_WORKERS.

MEMORY: each worker imports RDKit independently (~200-250 MB resident). On a
4 GB Docker allocation, shared with two Postgres containers and the webserver,
set FP_WORKERS to roughly half the core count rather than letting it default
to every CPU, in my case I set it to FP_WORKERS=4 as to not overload my 4 GB
Docker allocation.
"""

from __future__ import annotations

import logging
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd
from airflow.decorators import dag, task
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

from dags.default_args import DEFAULT_ARGS, START_DATE
from src import config
from src.fingerprints import compute_fingerprints_df
from src.s3_utils import delete_prefix, upload_json, upload_parquet
from src.sampling import ReservoirSampler
from src.source_molecules import load_supplied_sources

logger = logging.getLogger(__name__)

CHUNK = 20000
FP_WORKERS = int(os.environ.get("FP_WORKERS") or os.cpu_count() or 1)


@dag(
    dag_id="compute_fingerprints_dag",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,  # triggered by ingest_chembl_dag
    catchup=False,
    max_active_runs=1,
    tags=["de-school", "step:2"],
    doc_md=__doc__,
)
def compute_fingerprints_dag():

    @task
    def compute_and_upload() -> dict:
        """Fingerprint every molecule in silver, and sample the source molecules
        from the ones that actually produced a fingerprint.

        The sampling rides along on this pass rather than being a query of its
        own. RDKit rejects a small number of SMILES that passed the silver filter,
        and ``compute_fingerprints_df`` drops them, so sampling from
        ``silver.molecule`` can pick a molecule that has no fingerprint, which
        then disappears downstream without failing anything. Offering each
        chunk's surviving ids to a reservoir guarantees every chosen source has a
        fingerprint, costs no extra S3 reads, and holds only N ids in memory.
        """
        hook = PostgresHook(postgres_conn_id="postgres_dwh")
        engine = hook.get_sqlalchemy_engine()
        # Idempotency: part-NNNNN keys are overwritten by a re-run, but parts a
        # shorter run never reaches would survive and be picked up downstream by
        # list_keys(). Prune so this prefix holds exactly this run's output.
        delete_prefix(config.S3_BUCKET, f"{config.S3_PREFIX}/fingerprints/")

        # Random(None) seeds from the OS entropy pool; Random(42) reproduces a run.
        sampler = ReservoirSampler(config.N_SOURCE_MOLECULES, random.Random(config.RANDOM_SEED))
        # A seeded draw is only reproducible over a population in a fixed order,
        # so the sort is added exactly when a seed is set. Unseeded (the default)
        # it would cost an index scan over ~2.9M rows to order a stream nothing
        # depends on the order of.
        order_by = " ORDER BY chembl_id" if config.RANDOM_SEED is not None else ""

        total = 0
        with ProcessPoolExecutor(max_workers=FP_WORKERS) as pool:
            logger.info("Computing fingerprints with %d worker process(es)", FP_WORKERS)
            for i, chunk in enumerate(
                pd.read_sql(
                    f"SELECT chembl_id, canonical_smiles FROM silver.molecule{order_by}",
                    engine,
                    chunksize=CHUNK,
                )
            ):
                # chunksize batches multiple molecules per IPC round trip,
                # without it, ProcessPoolExecutor dispatches one at a time and
                # the pickling overhead can rival the fingerprint computation itself.
                fp_df = compute_fingerprints_df(chunk, map_fn=partial(pool.map, chunksize=200))
                upload_parquet(
                    config.S3_BUCKET,
                    f"{config.S3_PREFIX}/fingerprints/part-{i:05d}.parquet",
                    fp_df,
                )
                sampler.offer_many(fp_df["chembl_id"].tolist())
                total += len(fp_df)
                logger.info("Uploaded fingerprint part %d (%d rows)", i, len(fp_df))
        if total == 0:
            raise ValueError("No fingerprints were computed")

        logger.info(
            "Fingerprinted %d molecules; sampled %d source(s) from them (seed=%s)",
            total, len(sampler.result()),
            config.RANDOM_SEED if config.RANDOM_SEED is not None else "system entropy",
        )
        return {"total": total, "sample": sampler.result()}

    @task
    def choose_source_molecules(fingerprints: dict) -> int:
        """Publish the N source molecules to S3 so every downstream
        DAG works on the same set.

        Two ways to arrive at that set:

        * **Supplied** - ``SOURCE_MOLECULES_KEY`` names a file of chembl_ids in
          S3 ("a given input set of molecules"). Used verbatim.
        * **Sampled** (default) - the reservoir drawn in the previous task over
          the molecules that produced a fingerprint.

        Either way the result is one artefact, written once and read by the
        three downstream DAGs. That matters most in the sampled case: if each DAG
        sampled for itself they would disagree about which molecules they were
        working on, and the fact table would end up describing sources whose
        similarity was never computed.
        """
        if config.SOURCE_MOLECULES_KEY:
            chosen = load_supplied_sources(config.SOURCE_MOLECULES_BUCKET, config.SOURCE_MOLECULES_KEY)
            origin = f"supplied by s3://{config.SOURCE_MOLECULES_BUCKET}/{config.SOURCE_MOLECULES_KEY}"
        else:
            chosen = fingerprints["sample"]
            origin = "sampled from fingerprinted molecules"

        if not chosen:
            raise ValueError("No source molecules were chosen")
        if len(chosen) < config.N_SOURCE_MOLECULES:
            # Not fatal, a capped smoke run legitimately has fewer molecules
            # than N_SOURCE_MOLECULES, but it changes every count downstream,
            # so it must be visible in the log rather than inferred from them.
            logger.warning(
                "Only %d source molecule(s) available, fewer than the configured %d",
                len(chosen), config.N_SOURCE_MOLECULES,
            )

        upload_json(config.S3_BUCKET, f"{config.S3_PREFIX}/source_molecules.json", chosen)
        logger.info("Published %d source molecules (%s)", len(chosen), origin)
        return len(chosen)

    trigger_next = TriggerDagRunOperator(
        task_id="trigger_similarity",
        trigger_dag_id="compute_similarity_dag",
        wait_for_completion=False,
    )

    choose_source_molecules(compute_and_upload()) >> trigger_next


compute_fingerprints_dag()
