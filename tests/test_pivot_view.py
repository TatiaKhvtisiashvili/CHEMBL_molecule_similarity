"""Tests for pivot view, whose DDL is generated at runtime.

A static view cannot name columns after 10 run-dependent chembl_ids, so the SQL
is built as text, which makes the id values untrusted input reaching DDL, and
the injection guard as important as the shape of the query.
"""

import pytest

from src.pivot_view import VIEW_NAME, build_pivot_view_sql


def test_generates_one_column_per_source():
    ids = [f"CHEMBL{i}" for i in range(1, 11)]
    sql = build_pivot_view_sql(ids)
    for cid in ids:
        assert f'AS "{cid}"' in sql
    assert sql.count("MAX(CASE WHEN") == 10
    quoted = ", ".join(f"'{cid}'" for cid in ids)
    assert f"WHERE src.chembl_id IN ({quoted})" in sql
    assert f"CREATE OR REPLACE VIEW {VIEW_NAME}" in sql


def test_first_column_is_target_chembl_id():
    # "first column is the chembl_id of the target molecule".
    sql = build_pivot_view_sql(["CHEMBL1", "CHEMBL2"])
    assert "tgt.chembl_id AS target_chembl_id" in sql
    assert sql.index("target_chembl_id") < sql.index("MAX(CASE WHEN")
    assert "GROUP BY tgt.chembl_id" in sql


def test_empty_source_list_raises():
    with pytest.raises(ValueError):
        build_pivot_view_sql([])


def test_rejects_sql_injection_attempts():
    malicious = [
        "CHEMBL1'; DROP TABLE gold.dim_molecule; --",
        "a' OR '1'='1",
        "CHEMBL1 UNION SELECT",
    ]
    for value in malicious:
        with pytest.raises(ValueError, match="Unsafe chembl_id"):
            build_pivot_view_sql([value])
