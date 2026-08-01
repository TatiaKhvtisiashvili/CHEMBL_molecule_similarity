"""Tests for the offline seed dataset used by local end-to-end runs.

The seed set is a development convenience for scripts/run_local.py, not a
deliverable, so it is tested only for the two things a broken fixture would make
look like a pipeline bug: SMILES RDKit cannot parse, and frames that don't line
up or are too small.
"""

from rdkit import Chem

from scripts.seed_data import SEED_MOLECULES, build_seed_frames

REQUIRED_PROPS = {
    "chembl_id",
    "mw_freebase",
    "alogp",
    "psa",
    "cx_logp",
    "molecular_species",
    "full_mwt",
    "aromatic_rings",
    "heavy_atoms",
}


def test_every_seed_smiles_is_parseable():
    bad = [(cid, smi) for cid, _, smi in SEED_MOLECULES if Chem.MolFromSmiles(smi) is None]
    assert bad == [], f"unparseable SMILES in seed data: {bad}"


def test_build_returns_four_aligned_frames_with_the_spec_columns():
    lookup, mdict, props, structs = build_seed_frames()
    assert len(lookup) == len(mdict) == len(props) == len(structs)
    assert len(mdict) >= 100, "need at least 100 molecules to satisfy spec item 5"
    assert mdict["chembl_id"].is_unique
    assert REQUIRED_PROPS.issubset(set(props.columns))
    assert structs["canonical_smiles"].notna().all()
