"""Tests for the similarity helpers used by scripts/run_local.py.

compute_similarity_dag calls RDKit's BulkTanimotoSimilarity directly for the
full-scale run, so what is worth pinning here is the semantics the mart depends
on: a molecule scores 1.0 against itself, chemically related molecules score
higher than unrelated ones, and a source is never its own neighbour.
"""

import pandas as pd
import pytest

from src.fingerprints import compute_morgan_fp
from src.similarity import (
    compute_similarity_for_source,
    iter_similarity_tables,
    tanimoto,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
SALICYLIC = "O=C(O)c1ccccc1O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"


def test_identical_fingerprints_score_one():
    fp = compute_morgan_fp(ASPIRIN)
    assert tanimoto(fp, fp) == pytest.approx(1.0)


def test_related_molecules_score_higher_than_unrelated():
    aspirin = compute_morgan_fp(ASPIRIN)
    salicylic = compute_morgan_fp(SALICYLIC)
    caffeine = compute_morgan_fp(CAFFEINE)
    assert tanimoto(aspirin, salicylic) > tanimoto(aspirin, caffeine)


def _fp_frame():
    return pd.DataFrame(
        {
            "chembl_id": ["A", "B", "C"],
            "fingerprint": [
                compute_morgan_fp(ASPIRIN),
                compute_morgan_fp(SALICYLIC),
                compute_morgan_fp(CAFFEINE),
            ],
        }
    )


def test_similarity_tables_exclude_the_source_from_its_own_results():
    # Tanimoto 1.0 against itself would otherwise take rank 1 for every source;
    # load_mart_dag's validate_mart fails the run if any such row survives.
    df = _fp_frame()
    out = compute_similarity_for_source("A", df.iloc[0]["fingerprint"], df)
    assert "A" not in set(out["target_chembl_id"])
    assert len(out) == 2
    assert list(out.columns) == ["source_chembl_id", "target_chembl_id", "tanimoto_score"]

    # And the same holds for every source when the tables are streamed.
    tables = dict(iter_similarity_tables(df))
    assert set(tables) == {"A", "B", "C"}
    assert all(sid not in set(t["target_chembl_id"]) for sid, t in tables.items())
