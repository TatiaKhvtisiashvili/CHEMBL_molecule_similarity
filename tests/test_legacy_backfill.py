"""Tests for the optional cx_logp / molecular_species back-fill.

Two things are worth guarding. First, the extract must be filtered to the
referenced molecules at the Arrow level, a full-release extract is ~2.4M rows
and converting it to pandas first is the memory mistake this module exists to
avoid. Second, the back-fill must only ever turn NULLs into values, never
overwrite a value a future ChEMBL release restored.
"""

import io
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.legacy_backfill import (
    LEGACY_SCHEMA,
    backfill_dim_molecule,
    read_legacy_properties,
)


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


def _fake_s3(body: bytes):
    client = MagicMock()
    client.get_object.return_value = {"Body": io.BytesIO(body)}
    return client


EXTRACT = pd.DataFrame(
    {
        "chembl_id": ["CHEMBL1", "CHEMBL2", "CHEMBL3"],
        "cx_logp": [1.5, 2.5, 3.5],
        "molecular_species": ["NEUTRAL", "ACID", "BASE"],
    }
)


def test_reads_only_the_referenced_molecules():
    # An id the extract doesn't carry is simply absent, the dimension keeps its
    # NULL rather than the read failing.
    with patch("src.s3_utils.get_s3_client", return_value=_fake_s3(_parquet_bytes(EXTRACT))):
        df = read_legacy_properties("bucket", "legacy.parquet", ["CHEMBL1", "CHEMBL3", "CHEMBL999"])
    assert list(df["chembl_id"]) == ["CHEMBL1", "CHEMBL3"]
    assert list(df.columns) == LEGACY_SCHEMA


def test_accepts_molecule_chembl_id_as_the_key_column():
    extract = EXTRACT.rename(columns={"chembl_id": "molecule_chembl_id"})
    with patch("src.s3_utils.get_s3_client", return_value=_fake_s3(_parquet_bytes(extract))):
        df = read_legacy_properties("bucket", "legacy.parquet", ["CHEMBL2"])
    assert list(df["chembl_id"]) == ["CHEMBL2"]
    assert df.iloc[0]["cx_logp"] == 2.5


def test_csv_extract_is_supported():
    csv_bytes = EXTRACT.to_csv(index=False).encode("utf-8")
    with patch("src.s3_utils.get_s3_client", return_value=_fake_s3(csv_bytes)):
        df = read_legacy_properties("bucket", "legacy.csv", ["CHEMBL2"])
    assert df.iloc[0]["molecular_species"] == "ACID"


def test_unusable_extract_raises_rather_than_silently_filling_nothing():
    no_key = EXTRACT.rename(columns={"chembl_id": "some_other_key"})
    with patch("src.s3_utils.get_s3_client", return_value=_fake_s3(_parquet_bytes(no_key))):
        with pytest.raises(ValueError, match="no chembl_id column"):
            read_legacy_properties("bucket", "legacy.parquet", ["CHEMBL1"])

    no_columns = EXTRACT[["chembl_id"]].assign(alogp=[1.0, 2.0, 3.0])
    with patch("src.s3_utils.get_s3_client", return_value=_fake_s3(_parquet_bytes(no_columns))):
        with pytest.raises(ValueError, match="carries neither"):
            read_legacy_properties("bucket", "legacy.parquet", ["CHEMBL1"])


def test_backfill_uses_coalesce_so_live_values_win():
    conn = MagicMock()
    with patch("psycopg2.extras.execute_values") as execute_values:
        conn.cursor.return_value.__enter__.return_value.rowcount = 3
        backfill_dim_molecule(conn, EXTRACT)

    sql = execute_values.call_args[0][1]
    assert "COALESCE(d.cx_logp" in sql
    assert "COALESCE(d.molecular_species" in sql
    assert "UPDATE gold.dim_molecule" in sql
    rows = execute_values.call_args[0][2]
    assert len(rows) == 3
    assert rows[0] == ("CHEMBL1", 1.5, "NEUTRAL")
    conn.commit.assert_called_once()


def test_backfill_converts_nan_to_none():
    # psycopg2 sends NaN, which Postgres cannot cast to numeric.
    extract = pd.DataFrame(
        {"chembl_id": ["CHEMBL1"], "cx_logp": [float("nan")], "molecular_species": [None]}
    )
    conn = MagicMock()
    with patch("psycopg2.extras.execute_values") as execute_values:
        conn.cursor.return_value.__enter__.return_value.rowcount = 1
        backfill_dim_molecule(conn, extract)

    assert execute_values.call_args[0][2] == [("CHEMBL1", None, None)]


def test_empty_extract_is_a_no_op():
    conn = MagicMock()
    with patch("psycopg2.extras.execute_values") as execute_values:
        assert backfill_dim_molecule(conn, EXTRACT.iloc[0:0]) == 0
    execute_values.assert_not_called()
    conn.commit.assert_not_called()
