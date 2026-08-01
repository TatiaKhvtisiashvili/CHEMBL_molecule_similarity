-- One view is generated dynamically by src/pivot_view.py --
-- It chooses 10 random source molecules and create a pivot view where first column is the chembl_id
-- of the target molecule, rest columns are the source molecule’s chembl_id and each cell is the similarity
-- score of the corresponding source and target molecules.
-- see README "Known limitations" for why a static view cannot satisfy that requirement.)

-- Average similarity score per source molecule.
CREATE OR REPLACE VIEW gold.vw_avg_similarity_per_source AS
SELECT src.chembl_id                 AS source_chembl_id,
       AVG(f.similarity_score)       AS avg_similarity_score,
       COUNT(*)                      AS n_similar_molecules
FROM gold.fact_similarity_top10 f
JOIN gold.dim_molecule src ON src.molecule_sk = f.source_molecule_sk
GROUP BY src.chembl_id;

-- Average deviation of alogp of the similar (target) molecule from the source molecule.
CREATE OR REPLACE VIEW gold.vw_avg_alogp_deviation AS
SELECT src.chembl_id                        AS source_chembl_id,
       src.alogp                            AS source_alogp,
       AVG(tgt.alogp - src.alogp)           AS avg_alogp_deviation,
       AVG(ABS(tgt.alogp - src.alogp))      AS avg_abs_alogp_deviation
FROM gold.fact_similarity_top10 f
JOIN gold.dim_molecule src ON src.molecule_sk = f.source_molecule_sk
JOIN gold.dim_molecule tgt ON tgt.molecule_sk = f.target_molecule_sk
GROUP BY src.chembl_id, src.alogp;

-- One query: source, target, score, next most similar target relative to the
-- current row's target, and the 2nd most similar target for the current row's source.
CREATE OR REPLACE VIEW gold.vw_similarity_with_next_targets AS
SELECT
    src.chembl_id           AS source_chembl_id,
    tgt.chembl_id           AS target_chembl_id,
    f.similarity_score,
    f.rank_in_source,
    nxt.chembl_id           AS next_most_similar_target,
    second.chembl_id        AS second_most_similar_target_of_source
FROM gold.fact_similarity_top10 f
JOIN gold.dim_molecule src ON src.molecule_sk = f.source_molecule_sk
JOIN gold.dim_molecule tgt ON tgt.molecule_sk = f.target_molecule_sk
-- next most similar target compared to THIS row's target = rank + 1 for the same source
LEFT JOIN gold.fact_similarity_top10 f_next
       ON f_next.source_molecule_sk = f.source_molecule_sk
      AND f_next.rank_in_source     = f.rank_in_source + 1
LEFT JOIN gold.dim_molecule nxt ON nxt.molecule_sk = f_next.target_molecule_sk
-- 2nd most similar target of the current row's SOURCE molecule = rank 2, always
LEFT JOIN gold.fact_similarity_top10 f_second
       ON f_second.source_molecule_sk = f.source_molecule_sk
      AND f_second.rank_in_source     = 2
LEFT JOIN gold.dim_molecule second ON second.molecule_sk = f_second.target_molecule_sk;

-- Average similarity per source / (aromatic_rings, heavy_atoms) / heavy_atoms / whole dataset.
-- GROUPING SETS is used so the view contains NO UNION / UNION ALL.
-- GROUPING() distinguishes aggregation-produced NULLs from genuine data NULLs,
-- so only the former are replaced with 'TOTAL'.
CREATE OR REPLACE VIEW gold.vw_avg_similarity_grouping AS
SELECT
    CASE WHEN GROUPING(src.chembl_id)      = 1 THEN 'TOTAL'
         ELSE COALESCE(src.chembl_id, 'UNKNOWN') END           AS source_chembl_id,
    CASE WHEN GROUPING(src.aromatic_rings) = 1 THEN 'TOTAL'
         ELSE COALESCE(src.aromatic_rings::text, 'UNKNOWN') END AS source_aromatic_rings,
    CASE WHEN GROUPING(src.heavy_atoms)    = 1 THEN 'TOTAL'
         ELSE COALESCE(src.heavy_atoms::text, 'UNKNOWN') END    AS source_heavy_atoms,
    AVG(f.similarity_score)                                     AS avg_similarity_score,
    COUNT(*)                                                    AS n_pairs
FROM gold.fact_similarity_top10 f
JOIN gold.dim_molecule src ON src.molecule_sk = f.source_molecule_sk
GROUP BY GROUPING SETS (
    (src.chembl_id),                            -- 1.   per source molecule
    (src.aromatic_rings, src.heavy_atoms),      -- 2.  per aromatic_rings + heavy_atoms
    (src.heavy_atoms),                          -- 3. per heavy_atoms
    ()                                          -- 4.  whole dataset
);
