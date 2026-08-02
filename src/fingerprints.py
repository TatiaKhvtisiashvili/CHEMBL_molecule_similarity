"""Morgan fingerprint computation via RDKit (radius=2, nBits=2048 by spec)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

from src.config import FP_N_BITS, FP_RADIUS

logger = logging.getLogger(__name__)


def compute_morgan_fp(smiles: str, radius: int = FP_RADIUS, n_bits: int = FP_N_BITS) -> str | None:
    """Return the fingerprint as a bit-string (e.g. '0101...'), or None if the SMILES is invalid."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return fp.ToBitString()


def compute_fingerprints_df(
    structures_df: pd.DataFrame,
    map_fn: Callable[[Callable, Iterable], Iterable] = map,
) -> pd.DataFrame:
    """structures_df must have columns: chembl_id, canonical_smiles.
    Returns chembl_id, smiles, fingerprint, is_valid.

    ``map_fn`` computes one fingerprint per row; it defaults to the serial
    builtin ``map``. RDKit's per-molecule cost is real CPU work (parse +
    fingerprint + 2048-bit ToBitString), and on full ChEMBL (~2.9M molecules)
    that is the majority of this DAG's runtime -- pass a process pool's
    ``.map`` (e.g. ``ProcessPoolExecutor(...).map``) to spread it across cores
    instead of running single-threaded.
    """
    smiles = structures_df["canonical_smiles"].tolist()
    fingerprints = list(map_fn(compute_morgan_fp, smiles))
    out = pd.DataFrame(
        {
            "chembl_id": structures_df["chembl_id"].values,
            "smiles": smiles,
            "fingerprint": fingerprints,
        }
    )
    is_valid = out["fingerprint"].notna()
    n_invalid = (~is_valid).sum()
    if n_invalid:
        logger.warning("%d/%d SMILES failed to parse and were skipped", n_invalid, len(out))
    return out[is_valid].reset_index(drop=True)
