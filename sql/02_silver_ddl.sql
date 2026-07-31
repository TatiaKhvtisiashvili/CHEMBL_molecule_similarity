-- SILVER layer: cleaned, conformed, deduplicated. The three bronze molecule
-- tables are joined into one row per molecule, non-structure molecules are
-- dropped (nothing downstream can fingerprint them), and the PK enforces
-- uniqueness. This is the single source of truth every consumer reads.
CREATE SCHEMA IF NOT EXISTS silver;

DROP TABLE IF EXISTS silver.molecule;
CREATE TABLE silver.molecule (
    chembl_id         VARCHAR(20) PRIMARY KEY,
    molecule_type     VARCHAR(50),
    mw_freebase       NUMERIC(12,2),
    alogp             NUMERIC(12,3),
    psa               NUMERIC(12,3),
    cx_logp           NUMERIC(12,3),
    molecular_species VARCHAR(50),
    full_mwt          NUMERIC(12,2),
    aromatic_rings    SMALLINT,
    heavy_atoms       SMALLINT,
    canonical_smiles  TEXT NOT NULL,
    loaded_at         TIMESTAMP DEFAULT NOW()
);

INSERT INTO silver.molecule (
    chembl_id, molecule_type, mw_freebase, alogp, psa, cx_logp,
    molecular_species, full_mwt, aromatic_rings, heavy_atoms, canonical_smiles
)
SELECT md.chembl_id, md.molecule_type, cp.mw_freebase, cp.alogp, cp.psa, cp.cx_logp,
       cp.molecular_species, cp.full_mwt, cp.aromatic_rings, cp.heavy_atoms, cs.canonical_smiles
FROM bronze.molecule_dictionary md
JOIN bronze.compound_structures cs ON cs.chembl_id = md.chembl_id
LEFT JOIN bronze.compound_properties cp ON cp.chembl_id = md.chembl_id
WHERE cs.canonical_smiles IS NOT NULL
ON CONFLICT (chembl_id) DO NOTHING;
