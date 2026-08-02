# Local end-to-end pipeline run: seed -> bronze -> silver -> fingerprints ->
# similarity -> top10 -> mart -> views -> example results.

# Runs the exact same src/ functions the Airflow DAGs call, but against a local
# Postgres and with the offline seed dataset, so the whole flow can be verified
# (and README example results generated) without ChEMBL/S3 access.

# Usage:  python -m scripts.run_local --dsn "host=localhost port=5433 user=postgres password=test dbname=dwh"

from __future__ import annotations

import argparse
import logging
import os
import random

import psycopg2
from psycopg2 import extras

from scripts.seed_data import build_seed_frames
from src.config import TOP_N
from src.fingerprints import compute_fingerprints_df
from src.mart_loader import DIM_COLUMNS, build_dim_molecule, build_fact_similarity
from src.pivot_view import build_pivot_view_sql
from src.similarity import iter_similarity_tables
from src.top_n import select_top_n_for_all_sources

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("run_local")

SQL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sql")


def run_sql_file(conn, filename: str, **params) -> None:
    """Execute a file from sql/. `params`, if given, are substituted into
    `{placeholder}` markers in the file (only 03_gold_ddl.sql uses these)."""
    with open(os.path.join(SQL_DIR, filename)) as fh:
        sql = fh.read()
    if params:
        sql = sql.format(**params)
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    logger.info("Executed %s", filename)


def load_bronze(conn, lookup, mdict, props, structs) -> None:
    with conn.cursor() as cur:
        extras.execute_values(
            cur,
            "INSERT INTO bronze.chembl_id_lookup"
            " (chembl_id, entity_type, entity_id, status, last_active) VALUES %s",
            list(
                lookup[["chembl_id", "entity_type", "entity_id", "status", "last_active"]].itertuples(
                    index=False, name=None
                )
            ),
        )
        extras.execute_values(
            cur,
            "INSERT INTO bronze.molecule_dictionary (chembl_id, molecule_type, pref_name, max_phase) VALUES %s",
            list(mdict[["chembl_id", "molecule_type", "pref_name", "max_phase"]].itertuples(index=False, name=None)),
        )
        extras.execute_values(
            cur,
            f"INSERT INTO bronze.compound_properties ({', '.join(c for c in props.columns)}) VALUES %s",
            list(props.itertuples(index=False, name=None)),
        )
        extras.execute_values(
            cur,
            "INSERT INTO bronze.compound_structures"
            " (chembl_id, canonical_smiles, standard_inchi, standard_inchi_key) VALUES %s",
            list(
                structs[["chembl_id", "canonical_smiles", "standard_inchi", "standard_inchi_key"]].itertuples(
                    index=False, name=None
                )
            ),
        )
    conn.commit()
    logger.info("Bronze loaded: %d molecules", len(mdict))


def main(dsn: str, n_sources: int = 100, seed: int = 42) -> None:
    conn = psycopg2.connect(dsn)

    # Layer 1 & 2: bronze + silver
    lookup, mdict, props, structs = build_seed_frames()
    run_sql_file(conn, "01_bronze_ddl.sql")  # bronze schema + empty tables
    load_bronze(conn, lookup, mdict, props, structs)
    run_sql_file(conn, "02_silver_ddl.sql")  # silver table + INSERT..SELECT from bronze

    # Step 2: fingerprints
    fp_df = compute_fingerprints_df(structs)
    logger.info("Computed %d Morgan fingerprints (radius=2, nBits=2048)", len(fp_df))

    # Step 3 & 4: full similarity table per molecule. The seed set is tiny (~125
    # molecules), so materialising every table in a dict here is fine; the
    # Airflow pipeline streams these per-source to S3 instead of holding them.
    sim_by_source = dict(iter_similarity_tables(fp_df))
    logger.info("Computed full similarity tables for %d source molecules", len(sim_by_source))

    # Step 5: top-10 for 100 chosen molecules
    rng = random.Random(seed)
    all_ids = sorted(sim_by_source.keys())
    chosen = sorted(rng.sample(all_ids, min(n_sources, len(all_ids))))
    top10 = select_top_n_for_all_sources(sim_by_source, chosen)
    logger.info("Selected top-10 for %d source molecules -> %d fact rows", len(chosen), len(top10))
    logger.info(
        "Rows flagged has_duplicates_of_last_largest_score: %d",
        int(top10["has_duplicates_of_last_largest_score"].sum()),
    )

    # Step 6: data mart
    run_sql_file(conn, "03_gold_ddl.sql", top_n=TOP_N)
    # molecule_type comes from molecule_dictionary, the rest from compound_properties
    molecule_attrs = props.merge(mdict[["chembl_id", "molecule_type"]], on="chembl_id", how="left")
    dim = build_dim_molecule(top10, molecule_attrs)
    fact = build_fact_similarity(top10, dim)

    with conn.cursor() as cur:
        extras.execute_values(
            cur,
            f"INSERT INTO gold.dim_molecule ({', '.join(DIM_COLUMNS)}) VALUES %s ON CONFLICT (chembl_id) DO NOTHING",
            list(dim[DIM_COLUMNS].itertuples(index=False, name=None)),
        )
        cur.execute("SELECT chembl_id, molecule_sk FROM gold.dim_molecule")
        sk = dict(cur.fetchall())
        fact_rows = [
            (
                sk[r.source_chembl_id],
                sk[r.target_chembl_id],
                float(r.similarity_score),
                bool(r.has_duplicates_of_last_largest_score),
                int(r.rank_in_source),
            )
            for r in fact.itertuples(index=False)
            if r.source_chembl_id in sk and r.target_chembl_id in sk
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
    logger.info("Mart loaded: %d dim rows, %d fact rows", len(dim), len(fact_rows))

    # Step 7 & 8: views
    run_sql_file(conn, "04_gold_views.sql")

    with conn.cursor() as cur:
        cur.execute("""SELECT DISTINCT dm.chembl_id FROM gold.fact_similarity_top10 f
                       JOIN gold.dim_molecule dm ON dm.molecule_sk = f.source_molecule_sk
                       ORDER BY dm.chembl_id LIMIT 10""")
        pivot_sources = [r[0] for r in cur.fetchall()]
        cur.execute(build_pivot_view_sql(pivot_sources))
    conn.commit()
    logger.info("Created dynamic pivot view over: %s", pivot_sources)

    conn.close()
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--n-sources", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(args.dsn, args.n_sources, args.seed)
