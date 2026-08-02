-- BRONZE layer: 1:1 landed copies of four required ChEMBL tables.
-- No business logic, no filtering, no joins, whatever the API returned, typed
-- and keyed only so it can be upserted idempotently on retry. These tables ARE
-- the landing zone.
CREATE SCHEMA IF NOT EXISTS bronze;

DROP TABLE IF EXISTS bronze.chembl_id_lookup;
CREATE TABLE bronze.chembl_id_lookup (
    chembl_id     VARCHAR(20) PRIMARY KEY,
    entity_type   VARCHAR(50),
    entity_id     BIGINT,
    status        VARCHAR(20),
    last_active   INTEGER,
    loaded_at     TIMESTAMP DEFAULT NOW()
);

DROP TABLE IF EXISTS bronze.molecule_dictionary;
CREATE TABLE bronze.molecule_dictionary (
    chembl_id     VARCHAR(20) PRIMARY KEY,
    molecule_type VARCHAR(50),
    pref_name     VARCHAR(255),
    max_phase      NUMERIC(3,1),
    structure_type VARCHAR(10),
    chirality      SMALLINT,
    loaded_at      TIMESTAMP DEFAULT NOW()
);

DROP TABLE IF EXISTS bronze.compound_properties;
CREATE TABLE bronze.compound_properties (
    chembl_id         VARCHAR(20) PRIMARY KEY,
    mw_freebase       NUMERIC(12,2),
    alogp             NUMERIC(12,3),
    psa               NUMERIC(12,3),
    cx_logp           NUMERIC(12,3),
    molecular_species VARCHAR(50),
    full_mwt          NUMERIC(12,2),
    aromatic_rings    SMALLINT,
    heavy_atoms       SMALLINT,
    loaded_at         TIMESTAMP DEFAULT NOW()
);

DROP TABLE IF EXISTS bronze.compound_structures;
CREATE TABLE bronze.compound_structures (
    chembl_id          VARCHAR(20) PRIMARY KEY,
    canonical_smiles   TEXT,
    standard_inchi     TEXT,
    standard_inchi_key VARCHAR(27),
    loaded_at          TIMESTAMP DEFAULT NOW()
);

-- Resume checkpoints for the async ingest tasks. Dropped/recreated every DAG
-- run (same as the tables above), so checkpoints only span retries within a
-- single run, never carry over into the next scheduled run.
DROP TABLE IF EXISTS bronze._ingest_progress;
CREATE TABLE bronze._ingest_progress (
    resource     VARCHAR(50) PRIMARY KEY,
    next_offset  INTEGER NOT NULL,
    updated_at   TIMESTAMP DEFAULT NOW()
);
