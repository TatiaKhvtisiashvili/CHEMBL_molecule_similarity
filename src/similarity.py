"""Pairwise Tanimoto similarity computation from stored Morgan fingerprints."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from rdkit import DataStructs

logger = logging.getLogger(__name__)


def _bitstring_to_bitvect(bitstring: str):
    return DataStructs.CreateFromBitString(bitstring)


def tanimoto(fp1_bits: str, fp2_bits: str) -> float:
    bv1 = _bitstring_to_bitvect(fp1_bits)
    bv2 = _bitstring_to_bitvect(fp2_bits)
    return DataStructs.TanimotoSimilarity(bv1, bv2)


def compute_similarity_for_source(
    source_chembl_id: str,
    source_fp: str,
    all_fp_df: pd.DataFrame,
    exclude_self: bool = True,
    target_bvs: list | None = None,
) -> pd.DataFrame:
    """Compute Tanimoto of one source molecule against every molecule in all_fp_df.

    `target_bvs` lets the caller convert the fingerprint column to RDKit bit
    vectors ONCE and reuse it across every source molecule. Without it, the
    conversion is repeated per source, which is O(n^2) wasted work.
    """
    source_bv = _bitstring_to_bitvect(source_fp)
    if target_bvs is None:
        target_bvs = [_bitstring_to_bitvect(fp) for fp in all_fp_df["fingerprint"]]
    scores = DataStructs.BulkTanimotoSimilarity(source_bv, target_bvs)

    result = pd.DataFrame(
        {
            "source_chembl_id": source_chembl_id,
            "target_chembl_id": all_fp_df["chembl_id"].values,
            "tanimoto_score": np.asarray(scores, dtype="float32"),
        }
    )
    if exclude_self:
        result = result[result["target_chembl_id"] != source_chembl_id]
    return result.reset_index(drop=True)


def iter_similarity_tables(fp_df: pd.DataFrame, target_bvs: list | None = None):
    """Yield (source_chembl_id, similarity_dataframe) one source at a time.

    This is the memory-safe replacement for the old
    ``compute_full_similarity_table`` (which returned a dict of EVERY source's
    table at once and OOMs on full ChEMBL). Yielding lets the caller upload and
    discard each table before computing the next, so peak memory is one table
    plus the shared ``target_bvs`` list, not the whole N x N result.

    On full ChEMBL ``target_bvs`` is not built for the entire
    universe. Instead, the batched, part-by-part approach in
    ``compute_similarity_dag`` and this helper is reserved for small/test inputs.
    """
    if target_bvs is None:
        target_bvs = [_bitstring_to_bitvect(fp) for fp in fp_df["fingerprint"]]
    for row in fp_df.itertuples(index=False):
        yield row.chembl_id, compute_similarity_for_source(
            row.chembl_id, row.fingerprint, fp_df, target_bvs=target_bvs
        )
