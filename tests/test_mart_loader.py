import pandas as pd

from src.mart_loader import DIM_COLUMNS, build_dim_molecule, build_fact_similarity


def _top10():
    return pd.DataFrame(
        {
            "source_chembl_id": ["A", "A", "B"],
            "target_chembl_id": ["B", "C", "C"],
            "tanimoto_score": [0.9, 0.8, 0.7],
            "has_duplicates_of_last_largest_score": [False, False, True],
            "rank_in_source": [1, 2, 1],
        }
    )


def _props():
    return pd.DataFrame(
        {
            "chembl_id": ["A", "B", "C", "D_UNREFERENCED"],
            "molecule_type": ["Small molecule"] * 4,
            "mw_freebase": [180.2, 138.1, 194.2, 300.0],
            "alogp": [1.2, 1.4, -0.1, 5.0],
            "psa": [63.6, 57.5, 61.8, 20.0],
            "cx_logp": [1.3, 1.5, -0.2, 5.1],
            "molecular_species": ["ACID", "ACID", "NEUTRAL", "BASE"],
            "full_mwt": [180.2, 138.1, 194.2, 300.0],
            "aromatic_rings": [1, 1, 2, 3],
            "heavy_atoms": [13, 10, 14, 22],
        }
    )


def test_dim_contains_only_referenced_molecules():
    dim = build_dim_molecule(_top10(), _props())
    assert set(dim["chembl_id"]) == {"A", "B", "C"}
    assert "D_UNREFERENCED" not in set(dim["chembl_id"])


def test_dim_has_exactly_the_required_columns():
    dim = build_dim_molecule(_top10(), _props())
    assert list(dim.columns) == DIM_COLUMNS


def test_dim_is_deduplicated():
    props = pd.concat([_props(), _props()], ignore_index=True)
    dim = build_dim_molecule(_top10(), props)
    assert len(dim) == len(set(dim["chembl_id"])) == 3


def test_fact_shape_and_renamed_score_column():
    fact = build_fact_similarity(_top10(), build_dim_molecule(_top10(), _props()))
    assert "similarity_score" in fact.columns
    assert "tanimoto_score" not in fact.columns
    assert len(fact) == 3
    assert fact["has_duplicates_of_last_largest_score"].sum() == 1


def test_fact_resolves_surrogate_keys_when_the_dim_already_has_them():
    # load_mart_dag resolves molecule_sk in Postgres, but run_local.py passes a
    # dim that already carries them; both callers must get a usable fact table.
    dim = build_dim_molecule(_top10(), _props())
    dim["molecule_sk"] = range(1, len(dim) + 1)
    fact = build_fact_similarity(_top10(), dim)
    assert fact["source_molecule_sk"].notna().all()
    assert fact["target_molecule_sk"].notna().all()
