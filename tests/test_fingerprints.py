import pandas as pd

from src.fingerprints import compute_fingerprints_df, compute_morgan_fp

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"


def test_valid_smiles_returns_2048_bit_string():
    # Spec item 2 fixes nBits=2048; a fingerprint of any other width would score
    # against the wrong universe in the similarity stage.
    fp = compute_morgan_fp(ASPIRIN)
    assert fp is not None
    assert len(fp) == 2048
    assert set(fp) <= {"0", "1"}


def test_invalid_smiles_returns_none():
    # RDKit is noisy about bad input; the wrapper has to turn every flavour of
    # unparseable into None so compute_fingerprints_df can drop the row.
    for bad in ("", None, "not_a_smiles", "C(((", "XYZ123"):
        assert compute_morgan_fp(bad) is None, bad


def test_compute_fingerprints_df_drops_invalid_rows():
    df = pd.DataFrame(
        {
            "chembl_id": ["CHEMBL1", "CHEMBL2", "CHEMBL3"],
            "canonical_smiles": [ASPIRIN, "garbage(((", CAFFEINE],
        }
    )
    out = compute_fingerprints_df(df)
    assert len(out) == 2
    assert set(out["chembl_id"]) == {"CHEMBL1", "CHEMBL3"}
    assert list(out.columns) == ["chembl_id", "smiles", "fingerprint"]
    assert all(len(fp) == 2048 for fp in out["fingerprint"])


def test_compute_fingerprints_df_uses_the_given_map_fn():
    # A process pool's .map has this same (func, iterable) -> iterable shape;
    # verify it's actually routed through map_fn rather than a hardcoded loop.
    calls = []

    def counting_map(func, iterable):
        items = list(iterable)
        calls.append(items)
        return map(func, items)

    df = pd.DataFrame({"chembl_id": ["CHEMBL1", "CHEMBL2"], "canonical_smiles": [ASPIRIN, CAFFEINE]})
    out = compute_fingerprints_df(df, map_fn=counting_map)
    assert calls == [[ASPIRIN, CAFFEINE]]
    assert len(out) == 2
