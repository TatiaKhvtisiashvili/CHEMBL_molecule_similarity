"""DAG 3/5: Read fingerprints from S3 and compute the full Tanimoto similarity
table for each of the chosen source molecules, writing them back to S3.

MEMORY MODEL (this is the part that lets the pipeline run on full ChEMBL):

  * We never load every fingerprint into one DataFrame, and we NEVER build one
    Python list holding a bit vector for every molecule. On full ChEMBL that
    is approximately 2.4M x 2048-bit vectors and blows the container's RAM.
  * Instead we stream the fingerprint Parquet parts one at a time (each part
    is ~20k molecules, written by DAG 2). Only one part is resident at a time.
  * The ~100 source fingerprints are tiny, so they stay resident.

OUTPUT LAYOUT: the output is written as `similarity_by_source/<chembl_id>.parquet`,
one complete file per source molecule, ~2.9M rows each.

The awkward part is that the scoring order is the transpose of the output
layout: one pass over the fingerprint parts produces a 20k-row slice of EVERY
source's table, not one source's table. Writing an object per (source, part)
would mean ~14,500 uploads, which was this DAG's single largest cost, buffering
100 complete tables would need ~9 GB. Instead, src.s3_utils.ParquetSink keeps one
streaming Parquet writer open per source and appends each slice as a row group,
so ~100 objects are written rather than ~14,500.

Open writers are then the memory constraint: each holds a ~5 MB multipart upload
buffer, and all 100 at once was enough to get this task OOM-killed (exit -9) on
a 4 GB Docker allocation. So sources are processed in SOURCE_GROUPS groups with
only one group's writers open at a time. Peak memory is one fingerprint part
plus (N_SOURCES / SOURCE_GROUPS) buffers, regardless of how large ChEMBL is.
"""

from __future__ import annotations

import logging
import math
import os

import pandas as pd
import pyarrow as pa
from airflow.decorators import dag, task
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

from dags.default_args import DEFAULT_ARGS, START_DATE
from src import config
from src.s3_utils import (
    ParquetSink,
    delete_prefix,
    list_keys,
    read_json,
    read_parquet,
    upload_json,
    upload_parquet,
)

logger = logging.getLogger(__name__)

# How many passes to split the source molecules across. Open Parquet writers cost
# ~5 MB each in multipart upload buffers, so this is the knob that trades RAM for
# time: 100 sources / 4 groups = 25 writers open at once, ~125 MB. Raise it if the
# task is OOM-killed (exit -9), lower it to 1 on a machine with RAM to spare.
SOURCE_GROUPS = max(1, int(os.environ.get("SIM_SOURCE_GROUPS") or 4))

# Declared up front because ParquetSink opens a writer before it has seen any
# data: every row group appended to a file must match this exactly. float32
# halves the score column against float64 and is far more precision than a
# Tanimoto coefficient carries.
SIMILARITY_SCHEMA = pa.schema(
    [
        ("source_chembl_id", pa.string()),
        ("target_chembl_id", pa.string()),
        ("tanimoto_score", pa.float32()),
    ]
)


def _fingerprint_part_keys() -> list[str]:
    keys = [
        k
        for k in list_keys(config.S3_BUCKET, f"{config.S3_PREFIX}/fingerprints/")
        if k.endswith(".parquet")
    ]
    if not keys:
        raise ValueError("No fingerprint files found in S3")
    return sorted(keys)


@dag(
    dag_id="compute_similarity_dag",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["de-school", "step:3-4"],
    doc_md=__doc__,
)
def compute_similarity_dag():

    @task
    def collect_source_fingerprints() -> int:
        """First streaming pass: pick out the fingerprints of the chosen source
        molecules only. This is a tiny result (~100 rows) that the scoring pass
        keeps resident, so we never re-scan for them per part.

        This is also where a source molecule with no fingerprint is caught, and
        the two ways that can happen are handled differently:

        * **Sampled sources** (the default) are drawn from the fingerprints
          themselves, so a miss here is impossible by construction, it would
          mean the fingerprint prefix and the published list came from different
          runs. That is a bug, so it raises rather than quietly producing 97
          sources and 970 fact rows.
        * **Supplied sources** (SOURCE_MOLECULES_KEY) can legitimately name a
          molecule ChEMBL has no parseable structure for. Those are dropped with
          a warning and the published list is rewritten to match, so
          source_molecules.json keeps meaning "the sources actually being
          processed" and build_top10_dag's completeness check stays exact.
        """
        source_key = f"{config.S3_PREFIX}/source_molecules.json"
        chosen = read_json(config.S3_BUCKET, source_key)
        if not chosen:
            raise ValueError("source_molecules.json is empty or missing")
        sources = set(chosen)

        found = []
        for key in _fingerprint_part_keys():
            part = read_parquet(config.S3_BUCKET, key)
            hit = part[part["chembl_id"].isin(sources)]
            if not hit.empty:
                found.append(hit[["chembl_id", "fingerprint"]])
            del part  # free the part before loading the next one

        if not found:
            raise ValueError("None of the chosen source molecules have a fingerprint")

        source_fp = pd.concat(found, ignore_index=True).drop_duplicates("chembl_id")
        missing = sorted(sources - set(source_fp["chembl_id"]))
        if missing:
            if not config.SOURCE_MOLECULES_KEY:
                raise ValueError(
                    f"{len(missing)} sampled source molecule(s) have no fingerprint, which should be "
                    f"impossible - are fingerprints/ and source_molecules.json from the same run? "
                    f"First few: {missing[:10]}"
                )
            logger.warning(
                "%d supplied source molecule(s) have no fingerprint and are dropped: %s",
                len(missing), missing[:10],
            )
            upload_json(config.S3_BUCKET, source_key, sorted(source_fp["chembl_id"]))

        upload_parquet(config.S3_BUCKET, f"{config.S3_PREFIX}/source_fingerprints/all.parquet", source_fp)
        logger.info("Collected fingerprints for %d source molecules", len(source_fp))
        return len(source_fp)

    @task
    def score_sources_against_all(_n_sources: int) -> int:
        """Second streaming pass: read each fingerprint part (a batch of ~20k
        target molecules), score the sources against it, and append each source's
        slice to that source's own Parquet file.

        Sources are handled in SOURCE_GROUPS groups, and only one group's writers
        are open at a time. Every open writer holds a ~5 MB multipart upload
        buffer, so 100 at once needs ~0.5 GB on top of everything else in a 4 GB
        Docker allocation, which is what OOM-killed this task before the grouping.
        The price is that each group re-reads the fingerprint parts, but that only repeats
        the per-part work (S3 read + bit vector conversion), not the per-source scoring,
        so the stage grows by far less than a factor of SOURCE_GROUPS.
        """
        from rdkit import DataStructs

        source_fp = read_parquet(config.S3_BUCKET, f"{config.S3_PREFIX}/source_fingerprints/all.parquet")
        # Source bit vectors are few (~100) and tiny -> safe to keep all resident.
        source_bvs = [
            (row.chembl_id, DataStructs.CreateFromBitString(row.fingerprint))
            for row in source_fp.itertuples(index=False)
        ]

        part_keys = _fingerprint_part_keys()
        out_prefix = f"{config.S3_PREFIX}/similarity_by_source"

        # Idempotency: see the note in compute_fingerprints_dag. Pruned once, up
        # front, and only after the source fingerprints have been read
        # successfully, so a failure upstream of here leaves the previous run's
        # output intact, and a later group never deletes an earlier group's files.
        delete_prefix(config.S3_BUCKET, f"{out_prefix}/")
        # Batch-partitioned output from before task 4 was implemented literally.
        # Pruned so a bucket carried over from an older run doesn't keep ~145
        # obsolete objects nothing reads.
        delete_prefix(config.S3_BUCKET, f"{config.S3_PREFIX}/similarity_full/")

        group_size = math.ceil(len(source_bvs) / SOURCE_GROUPS)
        files_written = 0

        for group_no, start in enumerate(range(0, len(source_bvs), group_size), start=1):
            group = source_bvs[start : start + group_size]
            with ParquetSink(config.S3_BUCKET, SIMILARITY_SCHEMA) as sink:
                for batch_idx, key in enumerate(part_keys):
                    batch = read_parquet(config.S3_BUCKET, key)
                    # Convert this batch's fingerprints to bit vectors ONCE, reuse
                    # for every source in the group, then drop them.
                    batch_bvs = [DataStructs.CreateFromBitString(fp) for fp in batch["fingerprint"]]

                    for src_id, src_bv in group:
                        scores = DataStructs.BulkTanimotoSimilarity(src_bv, batch_bvs)
                        slice_df = pd.DataFrame(
                            {
                                "source_chembl_id": src_id,
                                "target_chembl_id": batch["chembl_id"].values,
                                "tanimoto_score": scores,
                            }
                        )
                        slice_df = slice_df[slice_df["target_chembl_id"] != src_id]
                        slice_df["tanimoto_score"] = slice_df["tanimoto_score"].astype("float32")
                        if slice_df.empty:
                            continue
                        sink.write(
                            f"{out_prefix}/{src_id}.parquet",
                            pa.Table.from_pandas(slice_df, schema=SIMILARITY_SCHEMA, preserve_index=False),
                        )

                    del batch, batch_bvs  # bound memory to a single part
                    logger.info(
                        "Group %d/%d: scored part %d/%d into %d open file(s)",
                        group_no, SOURCE_GROUPS, batch_idx + 1, len(part_keys), len(sink),
                    )
                files_written += len(sink)

        logger.info("Wrote %d per-source similarity tables to s3://%s/%s/", files_written, config.S3_BUCKET, out_prefix)
        return files_written

    trigger_next = TriggerDagRunOperator(
        task_id="trigger_top10",
        trigger_dag_id="build_top10_dag",
        wait_for_completion=False,
    )

    score_sources_against_all(collect_source_fingerprints()) >> trigger_next


compute_similarity_dag()
