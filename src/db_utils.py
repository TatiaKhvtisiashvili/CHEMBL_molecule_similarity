"""Bulk, checkpoint-friendly Postgres helpers used by the ingest DAG.

Airflow's ``hook.insert_rows()`` (the previous approach) defaults to one
``INSERT`` executed per row -- for full ChEMBL (millions of rows across three
tables) that is millions of individual round trips and is the dominant cost of
an ingest run. ``bulk_upsert`` uses psycopg2's ``execute_values`` instead: one
multi-row ``INSERT`` per page of rows.

``get_checkpoint`` / ``set_checkpoint`` let a task resume from where it left
off after a transient failure (e.g. a ChEMBL 5xx) instead of restarting the
whole multi-hour fetch from offset 0. Progress is stored in
``bronze._ingest_progress``, which is dropped and recreated by
``01_bronze_ddl.sql`` at the start of every DAG run, so checkpoints only
survive *retries within the same run*, never carry over between runs.

Isolation: every write here is an idempotent upsert (``ON CONFLICT``) against a
row set no other concurrent task touches, so Postgres' default READ COMMITTED
is sufficient, this is explained in more details in readme.
"""

from __future__ import annotations

from collections.abc import Sequence

from psycopg2.extras import execute_values


def bulk_upsert(
    conn,
    table: str,
    columns: Sequence[str],
    rows: Sequence[tuple],
    conflict_col: str,
    page_size: int = 1000,
) -> None:
    """Insert `rows` into `table`, skipping rows that collide on `conflict_col`.

    One round trip per `page_size` rows via execute_values, instead of one
    round trip per row. Commits before returning; caller owns `conn`.
    """
    if not rows:
        return
    cols = ", ".join(columns)
    sql = f"INSERT INTO {table} ({cols}) VALUES %s ON CONFLICT ({conflict_col}) DO NOTHING"
    with conn.cursor() as cur:
        execute_values(cur, sql, rows, page_size=page_size)
    conn.commit()


def get_checkpoint(conn, resource: str) -> int:
    """Return the offset to resume `resource` from, or 0 if there's none yet."""
    with conn.cursor() as cur:
        cur.execute("SELECT next_offset FROM bronze._ingest_progress WHERE resource = %s", (resource,))
        row = cur.fetchone()
    return row[0] if row else 0


def set_checkpoint(conn, resource: str, next_offset: int) -> None:
    """Record that `resource` has been durably ingested up to `next_offset`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO bronze._ingest_progress (resource, next_offset)
            VALUES (%s, %s)
            ON CONFLICT (resource) DO UPDATE SET next_offset = EXCLUDED.next_offset, updated_at = NOW()
            """,
            (resource, next_offset),
        )
    conn.commit()
