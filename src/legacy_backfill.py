"""Optional back-fill of cx_logp / molecular_species from an older ChEMBL release.

The problem
Ten dimension columns, eight come straight from ChEMBL 37. The
other two, ``cx_logp`` and ``molecular_species``, do not exist anywhere in
that release: not in ``compound_properties``, not in any other table, and not as
a field of any REST resource. They were carried by earlier releases and have
since been dropped upstream.

The columns stay in ``gold.dim_molecule`` and load as NULL, so the mart's shape
matches the specification exactly while staying honest that the current source
has no values for them. That is the default, and it requires nothing from the operator.

This module is the opt-in: the back-fill option. Put an extract from an older
release in S3 and ``load_mart_dag`` fills the two columns in for whichever
molecules the extract covers. The extract needs three columns, ``chembl_id``,
``cx_logp``, ``molecular_species``, and can be Parquet (preferred) or CSV;
see the README section "The cx_logp and
molecular_species decision" for how to produce one from a release dump.

Memory
A full-release extract is ~2.4M rows, but only the ~1,100 molecules the fact
table references are wanted. So the file is read as an Arrow table with three
columns and filtered before anything becomes a Python object, the same
technique ``src/top_n.py`` uses on the similarity tables, and for the same
reason: converting 2.4M ids to pandas first is what turns a small lookup into
hundreds of megabytes on a 4 GB allocation.
"""

from __future__ import annotations

import io
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# The two columns ChEMBL 37 no longer carries, plus the key they are joined on.
LEGACY_COLUMNS = ["cx_logp", "molecular_species"]
LEGACY_KEY_COLUMN = "chembl_id"
LEGACY_SCHEMA = [LEGACY_KEY_COLUMN, *LEGACY_COLUMNS]

# Column names an older dump might use for the key, mapped onto ours.
_KEY_ALIASES = ("chembl_id", "molecule_chembl_id", "molregno_chembl_id")


def _read_arrow(raw: bytes, key: str):
    """Read the extract into an Arrow table, Parquet or CSV."""
    import pyarrow.parquet as pq

    if key.lower().endswith(".csv") or key.lower().endswith(".csv.gz"):
        import pyarrow.csv as pacsv

        return pacsv.read_csv(io.BytesIO(raw))
    return pq.read_table(io.BytesIO(raw))


def read_legacy_properties(bucket: str, key: str, chembl_ids: list[str]) -> pd.DataFrame:
    """Return `chembl_id, cx_logp, molecular_species` for `chembl_ids` only.

    Rows for molecules outside `chembl_ids` are discarded at the Arrow level, so
    a full-release extract costs the same as a targeted one.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    from src.s3_utils import get_s3_client

    raw = get_s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
    table = _read_arrow(raw, key)

    names = {name.lower(): name for name in table.column_names}
    key_column = next((names[a] for a in _KEY_ALIASES if a in names), None)
    if key_column is None:
        raise ValueError(
            f"Legacy extract s3://{bucket}/{key} has no chembl_id column (found: {table.column_names[:10]})"
        )

    present = [c for c in LEGACY_COLUMNS if c in names]
    if not present:
        raise ValueError(
            f"Legacy extract s3://{bucket}/{key} carries neither {' nor '.join(LEGACY_COLUMNS)}"
        )
    if len(present) < len(LEGACY_COLUMNS):
        logger.warning(
            "Legacy extract supplies only %s; the rest stay NULL", ", ".join(present)
        )

    table = table.select([key_column] + [names[c] for c in present])
    wanted = pa.array([str(cid) for cid in chembl_ids], type=table.column(key_column).type)
    table = table.filter(pc.is_in(table.column(key_column), value_set=wanted))

    df = table.to_pandas()
    df.columns = [LEGACY_KEY_COLUMN] + present
    for column in LEGACY_COLUMNS:  # keep the frame's shape stable for the caller
        if column not in df.columns:
            df[column] = None
    df = df[LEGACY_SCHEMA].drop_duplicates(subset=[LEGACY_KEY_COLUMN]).reset_index(drop=True)
    logger.info(
        "Legacy extract s3://%s/%s covers %d of %d referenced molecules",
        bucket, key, len(df), len(chembl_ids),
    )
    return df


def backfill_dim_molecule(conn, legacy_df: pd.DataFrame) -> int:
    """Fill NULL cx_logp/molecular_species in gold.dim_molecule. Returns rows updated.

    COALESCE rather than a plain assignment: a value already in the dimension
    (which would mean a future ChEMBL release restored the column) always wins
    over the archived one. The back-fill can only turn NULLs into values, never
    overwrite live data.
    """
    from psycopg2 import extras

    if legacy_df.empty:
        logger.info("Legacy extract matched no referenced molecule; nothing to back-fill")
        return 0

    frame = legacy_df[LEGACY_SCHEMA].astype(object).where(pd.notna(legacy_df[LEGACY_SCHEMA]), None)
    rows = list(frame.itertuples(index=False, name=None))

    with conn.cursor() as cur:
        extras.execute_values(
            cur,
            """UPDATE gold.dim_molecule d
                  SET cx_logp           = COALESCE(d.cx_logp, v.cx_logp::numeric),
                      molecular_species = COALESCE(d.molecular_species, v.molecular_species::varchar)
                 FROM (VALUES %s) AS v(chembl_id, cx_logp, molecular_species)
                WHERE d.chembl_id = v.chembl_id::varchar""",
            rows,
        )
        updated = cur.rowcount
    conn.commit()
    logger.info("Back-filled cx_logp / molecular_species for %d dimension row(s)", updated)
    return updated
