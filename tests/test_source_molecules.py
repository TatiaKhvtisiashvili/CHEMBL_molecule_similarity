"""Tests for parsing a SUPPLIED source-molecule list.

A supplied file is untrusted input that reaches SQL generation (the ids become
column names in the task 8a pivot view), so the validation is tested as hard as
the parsing.
"""

import json

import pytest

from src.source_molecules import parse_source_molecules


def _parse(text, key=""):
    return parse_source_molecules(text.encode("utf-8"), key)


def test_json_list():
    assert _parse('["CHEMBL25", "CHEMBL59"]', "input.json") == ["CHEMBL25", "CHEMBL59"]


def test_json_object_with_named_list():
    assert _parse(json.dumps({"chembl_ids": ["CHEMBL59", "CHEMBL25"]})) == ["CHEMBL25", "CHEMBL59"]


def test_json_records_use_any_recognised_id_key():
    payload = json.dumps([{"chembl_id": "CHEMBL25"}, {"molecule_chembl_id": "CHEMBL59"}])
    assert _parse(payload) == ["CHEMBL25", "CHEMBL59"]


def test_csv_with_header_picks_the_id_column():
    assert _parse("name,chembl_id\naspirin,CHEMBL25\ncaffeine,CHEMBL113") == ["CHEMBL113", "CHEMBL25"]


def test_duplicates_blank_lines_and_whitespace_are_normalised_away():
    assert _parse("  CHEMBL25  \n\n\nCHEMBL25\nCHEMBL59\n") == ["CHEMBL25", "CHEMBL59"]


def test_utf8_bom_is_stripped():
    # Excel writes CSVs with a BOM; without utf-8-sig the first id keeps a
    # leading U+FEFF and fails validation for the wrong reason.
    assert parse_source_molecules(b"\xef\xbb\xbfCHEMBL25\n") == ["CHEMBL25"]


def test_empty_file_raises():
    with pytest.raises(ValueError, match="empty"):
        _parse("   ", "input.json")


def test_rejects_unsafe_ids():
    # These would otherwise be interpolated into the task 8a pivot view DDL.
    hostile = [
        "CHEMBL25'; DROP TABLE gold.dim_molecule; --",
        'CHEMBL25" OR "1"="1',
        "CHEMBL25; SELECT 1",
        "CHEMBL 25",
    ]
    for value in hostile:
        with pytest.raises(ValueError, match="Unsafe or malformed"):
            _parse(json.dumps([value]))
