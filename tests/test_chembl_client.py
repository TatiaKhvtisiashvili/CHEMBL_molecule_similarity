"""ChEMBL client tests. HTTP is mocked so no network access required.

This is the synchronous fallback path, src/chembl_async.py is what a real run
uses, and the record-shape helpers the two share are covered there. What is
specific to this module is the mapping of one /molecule record onto three bronze
tables, and pagination.

Endpoint mapping under test (verified against the official ChEMBL resource list):
  chembl_id_lookup    -> /chembl_id_lookup.json
  molecule_dictionary -> top-level fields of /molecule.json
  compound_properties -> nested molecule_properties
  compound_structures -> nested molecule_structures
"""

from unittest.mock import patch

from src.chembl_client import (
    COMPOUND_PROPERTY_FIELDS,
    COMPOUND_STRUCTURE_FIELDS,
    paginate,
    split_molecule_record,
)

SAMPLE_MOLECULE = {
    "molecule_chembl_id": "CHEMBL25",
    "molecule_type": "Small molecule",
    "pref_name": "ASPIRIN",
    "max_phase": 4,
    "structure_type": "MOL",
    "chirality": -1,
    "molecule_properties": {
        "mw_freebase": 180.16,
        "alogp": 1.31,
        "psa": 63.6,
        "cx_logp": 1.24,
        "molecular_species": "ACID",
        "full_mwt": 180.16,
        "aromatic_rings": 1,
        "heavy_atoms": 13,
    },
    "molecule_structures": {
        "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "standard_inchi": "InChI=1S/C9H8O4/...",
        "standard_inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    },
}


def test_split_produces_three_bronze_rows():
    md, cp, cs = split_molecule_record(SAMPLE_MOLECULE)
    assert md["chembl_id"] == cp["chembl_id"] == cs["chembl_id"] == "CHEMBL25"
    assert md["molecule_type"] == "Small molecule"
    assert cp["alogp"] == 1.31
    assert cs["canonical_smiles"] == "CC(=O)Oc1ccccc1C(=O)O"
    assert set(COMPOUND_STRUCTURE_FIELDS).issubset(set(cs.keys()))


def test_compound_properties_covers_every_dim_molecule_field():
    """dim_molecule (spec 6a) needs all of these; they live in molecule_properties."""
    _, cp, _ = split_molecule_record(SAMPLE_MOLECULE)
    required = {
        "mw_freebase",
        "alogp",
        "psa",
        "cx_logp",
        "molecular_species",
        "full_mwt",
        "aromatic_rings",
        "heavy_atoms",
    }
    assert required.issubset(set(cp.keys()))
    assert required.issubset(set(COMPOUND_PROPERTY_FIELDS))


def test_missing_or_null_nested_objects_yield_none_not_crash():
    """Biotherapeutics have no structures, and ChEMBL sends null rather than
    omitting the key -- `or {}` has to catch both without raising."""
    md, cp, cs = split_molecule_record({"molecule_chembl_id": "CHEMBL999"})
    assert md["chembl_id"] == "CHEMBL999"
    assert cp["alogp"] is None
    assert cs["canonical_smiles"] is None

    _, _, explicit_null = split_molecule_record(
        {"molecule_chembl_id": "CHEMBL1", "molecule_structures": None, "molecule_properties": None}
    )
    assert explicit_null["canonical_smiles"] is None


@patch("src.chembl_client._get")
def test_paginate_follows_next_link_and_stops(mock_get):
    mock_get.side_effect = [
        {"molecules": [{"id": 1}, {"id": 2}], "page_meta": {"next": "/next"}},
        {"molecules": [{"id": 3}], "page_meta": {"next": None}},
    ]
    assert len(list(paginate("molecule", max_records=100))) == 3
    assert mock_get.call_count == 2


@patch("src.chembl_client._get")
def test_paginate_sends_only_parameter(mock_get):
    # `only=` trims ~25 unused top-level fields off every record; losing it would
    # silently multiply the bytes pulled over the wire on a ~2.9M-record ingest.
    mock_get.return_value = {"molecules": [], "page_meta": {"next": None}}
    list(paginate("molecule", only="molecule_chembl_id", max_records=10))
    assert mock_get.call_args[0][1]["only"] == "molecule_chembl_id"
