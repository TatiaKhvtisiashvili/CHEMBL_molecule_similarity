"""Select top-N most similar molecules per source, flagging ties at the cutoff."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.config import TOP_N

if TYPE_CHECKING:  # import cost is paid only by type checkers, not at runtime
    import pyarrow as pa


def select_top_n_for_source(similarity_df: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """similarity_df columns: source_chembl_id, target_chembl_id, tanimoto_score
    (all rows must share the same source_chembl_id).

    Returns top_n rows with an added has_duplicates_of_last_largest_score flag
    and a 1-based rank_in_source column.

    Flag semantics: if the score at the rank-N cutoff is tied
    across MORE candidates than fit in the remaining slots, the included rows at
    that tied score are flagged True. If the cutoff score is unique (no tie
    overflow), flag is False.
    """
    if similarity_df.empty:
        return similarity_df.assign(rank_in_source=[], has_duplicates_of_last_largest_score=[])

    df = similarity_df.sort_values("tanimoto_score", ascending=False).reset_index(drop=True)

    if len(df) <= top_n:
        top = df.copy()
        top["rank_in_source"] = range(1, len(top) + 1)
        top["has_duplicates_of_last_largest_score"] = False
        return top

    cutoff_score = df.iloc[top_n - 1]["tanimoto_score"]
    total_at_cutoff = (df["tanimoto_score"] == cutoff_score).sum()
    included_at_cutoff = (df.iloc[:top_n]["tanimoto_score"] == cutoff_score).sum()
    overflow = total_at_cutoff > included_at_cutoff

    top = df.iloc[:top_n].copy()
    top["rank_in_source"] = range(1, top_n + 1)
    top["has_duplicates_of_last_largest_score"] = overflow & (top["tanimoto_score"] == cutoff_score)
    return top


def select_top_n_from_table(
    table: pa.Table, top_n: int = TOP_N, score_column: str = "tanimoto_score"
) -> pd.DataFrame:
    """select_top_n_for_source over an Arrow table, converting only the rows it keeps.

    Same result as ``select_top_n_for_source(table.to_pandas(), top_n)``, but
    without the ``to_pandas()`` on the full table. That conversion is what makes
    one of compute_similarity_dag's ~2.9M-row similarity files expensive: every
    target_chembl_id becomes a separate Python string object (~200 MB per file,
    against ~50 MB for the same column held as Arrow offsets plus one contiguous
    buffer), and repeating that per file is what OOM-killed build_top10 (exit -9)
    after a handful of files.

    So the cutoff, the top_n-th largest score, is found with an Arrow k-select
    over the score column alone, and the table is narrowed to rows scoring at or
    above it before anything becomes a Python object. The narrowing is safe for
    has_duplicates_of_last_largest_score precisely because the filter is ``>=``:
    EVERY row tied at the cutoff survives it, so select_top_n_for_source still
    sees the true tie count and flags exactly what it would have flagged on the
    full table.
    """
    import pyarrow.compute as pc  # imported lazily: only this path needs it

    if table.num_rows > top_n:
        kth = pc.select_k_unstable(table, k=top_n, sort_keys=[(score_column, "descending")])
        cutoff = table.column(score_column).take(kth)[-1]
        table = table.filter(pc.greater_equal(table.column(score_column), cutoff))

    return select_top_n_for_source(table.to_pandas(), top_n)


def select_top_n_for_all_sources(
    similarity_by_source: dict[str, pd.DataFrame], source_ids: list[str], top_n: int = TOP_N
) -> pd.DataFrame:
    """Apply select_top_n_for_source across the chosen 100 source molecules and concat.

    Used by scripts/run_local.py, where every source's similarity table is
    already in memory at once. On full ChEMBL, build_top10_dag reads one
    source's table at a time and uses select_top_n_from_table instead.
    """
    frames = []
    for sid in source_ids:
        sim_df = similarity_by_source[sid]
        frames.append(select_top_n_for_source(sim_df, top_n))
    return pd.concat(frames, ignore_index=True)
