"""Tests for the bulk-upsert / checkpoint helpers. psycopg2 is mocked, no
real Postgres connection required."""

from unittest.mock import MagicMock, patch

from src.db_utils import bulk_upsert, get_checkpoint, set_checkpoint


def _mock_conn():
    conn = MagicMock()
    cur = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    return conn, cur


@patch("src.db_utils.execute_values")
def test_bulk_upsert_uses_execute_values_not_row_by_row(mock_execute_values):
    conn, cur = _mock_conn()
    rows = [("A", 1), ("B", 2)]
    bulk_upsert(conn, "bronze.t", ["chembl_id", "x"], rows, conflict_col="chembl_id")

    mock_execute_values.assert_called_once()
    args, kwargs = mock_execute_values.call_args
    assert args[0] is cur
    assert "INSERT INTO bronze.t (chembl_id, x)" in args[1]
    assert "ON CONFLICT (chembl_id) DO NOTHING" in args[1]
    assert args[2] == rows
    conn.commit.assert_called_once()


@patch("src.db_utils.execute_values")
def test_bulk_upsert_skips_empty_rows(mock_execute_values):
    conn, _ = _mock_conn()
    bulk_upsert(conn, "bronze.t", ["chembl_id"], [], conflict_col="chembl_id")
    mock_execute_values.assert_not_called()
    conn.commit.assert_not_called()


def test_get_checkpoint_returns_zero_when_missing():
    conn, cur = _mock_conn()
    cur.fetchone.return_value = None
    assert get_checkpoint(conn, "molecule") == 0


def test_get_checkpoint_returns_stored_offset():
    conn, cur = _mock_conn()
    cur.fetchone.return_value = (42000,)
    assert get_checkpoint(conn, "molecule") == 42000


def test_set_checkpoint_upserts_and_commits():
    conn, cur = _mock_conn()
    set_checkpoint(conn, "molecule", 5000)
    sql = cur.execute.call_args[0][0]
    params = cur.execute.call_args[0][1]
    assert "INSERT INTO bronze._ingest_progress" in sql
    assert "ON CONFLICT (resource) DO UPDATE" in sql
    assert params == ("molecule", 5000)
    conn.commit.assert_called_once()
