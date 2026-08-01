"""Verify top10.parquet against the per-source similarity tables it came from.

The invariant queries in README section 8 check the mart's *internal*
consistency -- no self-matches, exactly 10 rows per source, ranks in descending
score order. All of those hold just as well for a top-10 that is tidy and wrong,
because none of them looks at the similarity scores the selection was made from.

This does. For each sampled source it re-derives the answer from that source's
own Parquet table with a plain full sort -- deliberately NOT the Arrow k-select
path the pipeline uses, so a bug in that path cannot hide itself -- and compares:

  * the 10 scores, in rank order;
  * has_duplicates_of_last_largest_score, recomputed by counting how many rows in
    the FULL table share the rank-10 score against how many of them were kept.

Run it inside the stack, where the AWS credentials and S3_PREFIX already live:

    docker compose exec airflow-scheduler python -m scripts.verify_top10
    docker compose exec airflow-scheduler python -m scripts.verify_top10 --all

Exit code is 0 if every checked source agrees, 1 otherwise.
"""

from __future__ import annotations

import argparse
import random
import sys

import numpy as np

from src import config
from src.s3_utils import read_parquet, read_parquet_table


def check_source(top10, source_id: str) -> list[str]:
    """Return a list of disagreements for one source -- empty means it checks out."""
    got = top10[top10["source_chembl_id"] == source_id].sort_values("rank_in_source")

    # Only the score column is needed, and it is the cheap one: ~12 MB of float32
    # against ~2.9M target ids that this check never looks at.
    table = read_parquet_table(
        config.S3_BUCKET,
        f"{config.S3_PREFIX}/similarity_by_source/{source_id}.parquet",
        columns=["tanimoto_score"],
    )
    scores = np.sort(table.column("tanimoto_score").to_numpy(zero_copy_only=False))[::-1]

    expected_n = min(config.TOP_N, len(scores))
    expected = scores[:expected_n]
    actual = got["tanimoto_score"].to_numpy()

    problems = []
    if len(actual) != expected_n:
        return [f"expected {expected_n} rows, mart has {len(actual)}"]
    if not np.array_equal(actual, expected):
        return [f"scores differ: top10={list(actual)} vs parquet={list(expected)}"]

    if expected_n:
        cutoff = expected[-1]
        total_at_cutoff = int((scores == cutoff).sum())
        kept_at_cutoff = int((actual == cutoff).sum())
        # The flag marks the kept rows AT the cutoff, and only when more rows were
        # tied there than there were slots left for them.
        expected_flagged = kept_at_cutoff if total_at_cutoff > kept_at_cutoff else 0
        actual_flagged = int(got["has_duplicates_of_last_largest_score"].sum())
        if actual_flagged != expected_flagged:
            problems.append(
                f"tie flag: expected {expected_flagged} flagged row(s), top10 has "
                f"{actual_flagged} ({total_at_cutoff} rows scored {cutoff}, {kept_at_cutoff} kept)"
            )

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=5, help="how many sources to check (default 5)")
    parser.add_argument("--all", action="store_true", help="check every source (~13 s each)")
    args = parser.parse_args()

    top10 = read_parquet(config.S3_BUCKET, f"{config.S3_PREFIX}/top10/top10.parquet")
    sources = sorted(top10["source_chembl_id"].unique())
    print(f"top10.parquet: {len(top10)} rows, {len(sources)} sources")

    chosen = sources if args.all else random.sample(sources, min(args.sample, len(sources)))
    failures = 0
    for source_id in sorted(chosen):
        problems = check_source(top10, source_id)
        if problems:
            failures += 1
            print(f"FAIL {source_id}")
            for problem in problems:
                print(f"       {problem}")
        else:
            print(f"  ok {source_id}")

    print(f"\n{len(chosen) - failures}/{len(chosen)} source(s) verified against their own similarity table")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
