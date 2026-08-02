"""
Spec item 8a requires a pivot view over 10 RANDOM source molecules.

A static SQL view cannot have column names for 10 arbitrary, run-dependent
chembl_ids, so the view DDL is generated at runtime and executed via
CREATE OR REPLACE VIEW. This module builds that SQL.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

VIEW_NAME = "gold.vw_pivot_10_random_sources"


def build_pivot_view_sql(source_chembl_ids: list[str], view_name: str = VIEW_NAME) -> str:
    """Generate CREATE OR REPLACE VIEW SQL pivoting similarity_score by source molecule.

    First column = target molecule chembl_id; remaining columns = one per source
    molecule chembl_id; each cell = the similarity score of that source/target pair.
    """
    if not source_chembl_ids:
        raise ValueError("source_chembl_ids must not be empty")

    for cid in source_chembl_ids:
        # chembl ids are alphanumeric; reject anything else to prevent SQL injection
        if not cid.replace("_", "").isalnum():
            raise ValueError(f"Unsafe chembl_id for dynamic SQL: {cid!r}")

    pivot_cols = ",\n".join(
        f"""    MAX(CASE WHEN src.chembl_id = '{cid}' THEN f.similarity_score END) AS "{cid}\""""
        for cid in source_chembl_ids
    )

    in_list = ", ".join(f"'{cid}'" for cid in source_chembl_ids)

    return f"""DROP VIEW IF EXISTS {view_name};
    CREATE OR REPLACE VIEW {view_name} AS
    SELECT
        tgt.chembl_id AS target_chembl_id,
    {pivot_cols}
    FROM gold.fact_similarity_top10 f
    JOIN gold.dim_molecule src ON src.molecule_sk = f.source_molecule_sk
    JOIN gold.dim_molecule tgt ON tgt.molecule_sk = f.target_molecule_sk
    WHERE src.chembl_id IN ({in_list})
    GROUP BY tgt.chembl_id
    ORDER BY tgt.chembl_id;"""


def pick_random_sources(conn, n: int = 10, seed: float | None = None) -> list[str]:
    """Select n random source molecules from the fact table. Pass `seed` for reproducibility."""
    with conn.cursor() as cur:
        if seed is not None:
            cur.execute("SELECT setseed(%s)", (seed,))
        cur.execute(
            """SELECT chembl_id FROM (
                   SELECT DISTINCT dm.chembl_id
                   FROM gold.fact_similarity_top10 f
                   JOIN gold.dim_molecule dm ON dm.molecule_sk = f.source_molecule_sk
               ) s
               ORDER BY random() LIMIT %s""",
            (n,),
        )
        return [r[0] for r in cur.fetchall()]


def create_pivot_view(conn, n: int = 10, seed: float | None = 0.42) -> str:
    """Pick n random sources, build and execute the pivot view DDL. Returns the SQL used."""
    sources = pick_random_sources(conn, n=n, seed=seed)
    sql = build_pivot_view_sql(sources)
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    logger.info("Created %s over sources: %s", VIEW_NAME, sources)
    return sql
