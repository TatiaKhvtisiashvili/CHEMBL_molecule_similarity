"""DAG 4/5: Select the top-10 most similar molecules for each chosen source
molecule and flag ties at the cutoff.

compute_similarity_dag writes `similarity_by_source/<chembl_id>.parquet`: one
complete ~2.9M-row table per chosen source molecule. One file is
therefore one source's entire table, so the top-10 is taken a file at a time
and only one file is ever resident.

Three things keep that resident table inside the container's memory. Airflow
runs on the LocalExecutor here, so this task is a subprocess of the scheduler
container and shares its memory with the scheduler and DAG processor, the
headroom is a few hundred MB, not the whole machine.
  - source_chembl_id is not decoded. It carries the same id on all ~2.9M rows
    and that id is already in the object key, so reading it was the single
    largest cost of opening one of these files. Parquet is columnar, so the
    column is simply skipped rather than read and discarded.
  - the file stays an Arrow table until it has been narrowed to the ~10 rows
    that survive. Converting it to pandas first would turn every one of the
    ~2.9M target_chembl_id values into a separate Python string object; doing
    that once per file is what OOM-killed this task (exit -9) at file 8/100.
  - each table is released before the next one is read, so peak memory is one
    file's two Arrow columns, not the sum over ~100 files.
"""

from __future__ import annotations

import logging

import pandas as pd
from airflow.decorators import dag, task
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

from dags.default_args import DEFAULT_ARGS, START_DATE
from src import config
from src.s3_utils import list_keys, read_json, read_parquet_table, upload_parquet
from src.top_n import select_top_n_from_table

logger = logging.getLogger(__name__)

# Column order of top10.parquet, which src.mart_loader reads back by name.
TOP10_COLUMNS = [
    "source_chembl_id", "target_chembl_id", "tanimoto_score",
    "rank_in_source", "has_duplicates_of_last_largest_score",
]


@dag(
    dag_id="build_top10_dag",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["de-school", "step:5"],
    doc_md=__doc__,
)
def build_top10_dag():

    @task
    def choose_source_molecules() -> list[str]:
        chosen = read_json(config.S3_BUCKET, f"{config.S3_PREFIX}/source_molecules.json")
        if not chosen:
            raise ValueError("source_molecules.json is empty or missing")
        logger.info("Loaded %d source molecules", len(chosen))
        return chosen

    @task
    def build_top10(chosen: list[str]) -> int:
        part_keys = sorted(
            k
            for k in list_keys(config.S3_BUCKET, f"{config.S3_PREFIX}/similarity_by_source/")
            if k.endswith(".parquet")
        )
        if not part_keys:
            raise ValueError("No per-source similarity tables found in S3")

        # source_molecules.json, not the bucket listing, decides which molecules
        # are in scope: a stale file left behind by an earlier run must not add a
        # 101st source.
        chosen_set = set(chosen)
        frames = []
        covered = set()

        for n, key in enumerate(part_keys, start=1):
            source_id = key.rsplit("/", 1)[-1].removesuffix(".parquet")
            if source_id not in chosen_set:
                continue

            similarity = read_parquet_table(
                config.S3_BUCKET, key, columns=["target_chembl_id", "tanimoto_score"]
            )
            top = select_top_n_from_table(similarity, config.TOP_N)
            top["source_chembl_id"] = source_id
            frames.append(top[TOP10_COLUMNS])
            covered.add(source_id)
            del similarity, top  # free this table before the next one is read

            logger.info("Took top-%d for %s (file %d/%d)", config.TOP_N, source_id, n, len(part_keys))

        if not frames:
            raise ValueError("No similarity tables found for any source molecule")

        # Every chosen source must have contributed, or the mart silently
        # describes fewer molecules than the run claims to have searched. The
        # old code only caught the all-or-nothing case, so losing 3 of 100
        # sources produced a green run and a 970-row fact table.
        uncovered = sorted(chosen_set - covered)
        if uncovered:
            raise ValueError(
                f"{len(uncovered)} of {len(chosen_set)} source molecule(s) have no similarity table in "
                f"s3://{config.S3_BUCKET}/{config.S3_PREFIX}/similarity_by_source/. First few: {uncovered[:10]}"
            )

        top10 = pd.concat(frames, ignore_index=True)
        if top10.empty:
            raise ValueError("No similarity tables found for any source molecule")

        upload_parquet(config.S3_BUCKET, f"{config.S3_PREFIX}/top10/top10.parquet", top10)
        logger.info(
            "Top-10 built: %d rows, %d flagged",
            len(top10),
            int(top10["has_duplicates_of_last_largest_score"].sum()),
        )
        return len(top10)

    trigger_next = TriggerDagRunOperator(
        task_id="trigger_mart",
        trigger_dag_id="load_mart_dag",
        wait_for_completion=False,
    )

    build_top10(choose_source_molecules()) >> trigger_next


build_top10_dag()
