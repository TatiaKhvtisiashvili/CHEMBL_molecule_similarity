"""Loads the top-10 Parquet output into the gold.dim_molecule/gold.fact_similarity_top10 tables."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

DIM_COLUMNS = [
    "chembl_id",
    "molecule_type",
    "mw_freebase",
    "alogp",
    "psa",
    "cx_logp",
    "molecular_species",
    "full_mwt",
    "aromatic_rings",
    "heavy_atoms",
]


def build_dim_molecule(top10_df: pd.DataFrame, molecule_properties_df: pd.DataFrame) -> pd.DataFrame:
    """Return dim rows ONLY for chembl_ids referenced (as source or target) in top10_df,
        ("only molecules referred by the fact tables")."""
    referenced_ids = pd.unique(pd.concat([top10_df["source_chembl_id"], top10_df["target_chembl_id"]]))
    dim = molecule_properties_df[molecule_properties_df["chembl_id"].isin(referenced_ids)]
    dim = dim[DIM_COLUMNS].drop_duplicates(subset=["chembl_id"]).reset_index(drop=True)

    missing = set(referenced_ids) - set(dim["chembl_id"])
    if missing:
        logger.warning(
            "%d referenced chembl_ids have no property row and will be absent from dim_molecule: %s",
            len(missing),
            sorted(missing)[:10],
        )
    return dim


def build_fact_similarity(top10_df: pd.DataFrame, dim_df: pd.DataFrame) -> pd.DataFrame:
    """Resolve chembl_id -> molecule_sk and shape the fact table"""
    sk_lookup = dim_df.set_index("chembl_id")["molecule_sk"] if "molecule_sk" in dim_df.columns else None
    fact = top10_df.copy()
    if sk_lookup is not None:
        fact["source_molecule_sk"] = fact["source_chembl_id"].map(sk_lookup)
        fact["target_molecule_sk"] = fact["target_chembl_id"].map(sk_lookup)
    return fact[
        [
            "source_chembl_id",
            "target_chembl_id",
            "tanimoto_score",
            "has_duplicates_of_last_largest_score",
            "rank_in_source",
        ]
        + (["source_molecule_sk", "target_molecule_sk"] if sk_lookup is not None else [])
    ].rename(columns={"tanimoto_score": "similarity_score"})


def load_to_postgres(dim_df: pd.DataFrame, fact_df: pd.DataFrame, conn) -> None:
    """Load via psycopg2 connection using execute_values for efficiency.
    `conn` is an open psycopg2 connection; caller manages commit/rollback/close."""
    from psycopg2 import extras

    with conn.cursor() as cur:
        # pandas turns nullable integer columns into float64 with NaN, psycopg2
        # sends NaN, which Postgres cannot cast to SMALLINT. Convert to None so
        # they arrive as proper SQL NULLs.
        clean = dim_df[DIM_COLUMNS].astype(object).where(pd.notna(dim_df[DIM_COLUMNS]), None)
        dim_rows = list(clean.itertuples(index=False, name=None))
        extras.execute_values(
            cur,
            f"""INSERT INTO gold.dim_molecule ({", ".join(DIM_COLUMNS)})
                VALUES %s ON CONFLICT (chembl_id) DO NOTHING""",
            dim_rows,
        )

        cur.execute("SELECT chembl_id, molecule_sk FROM gold.dim_molecule")
        sk_map = dict(cur.fetchall())

        fact_rows = [
            (
                sk_map[row.source_chembl_id],
                sk_map[row.target_chembl_id],
                row.similarity_score,
                bool(row.has_duplicates_of_last_largest_score),
                int(row.rank_in_source),
            )
            for row in fact_df.itertuples(index=False)
            if row.source_chembl_id in sk_map and row.target_chembl_id in sk_map
        ]
        extras.execute_values(
            cur,
            """INSERT INTO gold.fact_similarity_top10
               (source_molecule_sk, target_molecule_sk, similarity_score,
                has_duplicates_of_last_largest_score, rank_in_source)
               VALUES %s ON CONFLICT (source_molecule_sk, target_molecule_sk) DO NOTHING""",
            fact_rows,
        )
    conn.commit()
    logger.info("Loaded %d dim rows, %d fact rows", len(dim_rows), len(fact_rows))
