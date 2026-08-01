-- GOLD layer: the data mart,Star schema, modelled for
-- consumption rather than for storage -- surrogate keys, one dimension, one
-- fact, and the views in 04_gold_views.sql built on top of them.
CREATE SCHEMA IF NOT EXISTS gold;

DROP TABLE IF EXISTS gold.fact_similarity_top10 CASCADE;
DROP TABLE IF EXISTS gold.dim_molecule CASCADE;

-- Dimension table: only molecules referred to by the fact table.
CREATE TABLE gold.dim_molecule (
    molecule_sk       BIGSERIAL PRIMARY KEY,
    chembl_id         VARCHAR(20) UNIQUE NOT NULL,
    molecule_type     VARCHAR(50),
    mw_freebase       NUMERIC(12,2),
    alogp             NUMERIC(12,3),
    psa               NUMERIC(12,3),
    cx_logp           NUMERIC(12,3),
    molecular_species VARCHAR(50),
    full_mwt          NUMERIC(12,2),
    aromatic_rings    SMALLINT,
    heavy_atoms       SMALLINT
);

-- Fact table: source ref, target ref, Tanimoto score, duplicate flag.
CREATE TABLE gold.fact_similarity_top10 (
    fact_id                              BIGSERIAL PRIMARY KEY,
    source_molecule_sk                   BIGINT NOT NULL REFERENCES gold.dim_molecule(molecule_sk),
    target_molecule_sk                   BIGINT NOT NULL REFERENCES gold.dim_molecule(molecule_sk),
    similarity_score                     NUMERIC(7,6) NOT NULL,
    has_duplicates_of_last_largest_score BOOLEAN NOT NULL DEFAULT FALSE,
    rank_in_source                       SMALLINT NOT NULL,
    CONSTRAINT uq_source_target UNIQUE (source_molecule_sk, target_molecule_sk),
    -- {{top_n}} is substituted with config.TOP_N by the caller, so the guard tracks
    -- the configured top-N instead of silently rejecting valid rows if it changes.
    CONSTRAINT ck_rank CHECK (rank_in_source BETWEEN 1 AND {top_n})
);

CREATE INDEX idx_fact_source ON gold.fact_similarity_top10(source_molecule_sk);
CREATE INDEX idx_fact_target ON gold.fact_similarity_top10(target_molecule_sk);
CREATE INDEX idx_fact_rank   ON gold.fact_similarity_top10(source_molecule_sk, rank_in_source);
