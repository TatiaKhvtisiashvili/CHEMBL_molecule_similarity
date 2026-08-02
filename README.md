# ChEMBL Molecule Similarity Pipeline

---

## Contents

|    | Section                                         |                                             |
|----|-------------------------------------------------|---------------------------------------------|
| 1  | [Overview](#Overview)                           | What it does                                |
| 2  | [The pipeline](#the-pipeline)                   | Five DAGs, what each produces               |
| 3  | [Warehouse design](#warehouse-design`) | Medallion layers and why          |
| 4  | [Repository layout](#repository-layout)         | Where everything lives                    |
| 5  | [Quick start](#quick-start)                     | Config and launch                           |
| 6  | [Running the pipeline](#running-the-pipeline)   | Triggering, tuning, timings         |
| 7  | [Data mart and views](#data-mart-and-views)     | Tables, views, task mapping           |
| 8  | [Results](#results)                             | Actual output from a full run               |
| 9  | [Design decisions](#design-decisions)           | Why it is built this way                    |
| 10 | [Testing](#testing)                             | Running the suite, regenerating the results |

---

## Overview

Pulls ChEMBL's catalogue of drug-like molecules from the API, encodes each
molecule as a Morgan fingerprint (2048-bit vector of substructures), and
compares them via Tanimoto similarity (0 to 1) to find the **10 most
structurally similar molecules** for each of 100 chosen molecules.

Orchestrated with Airflow, backed by AWS S3 - outputs land under
`final_task/lastname_firstname/` (mine: `final_task/khvtisiashvili_tatia/`) -
and served from a queryable PostgreSQL data mart with analytical views.
---

## The pipeline

Five Airflow DAGs run in sequence, each triggering the next:

```
ingest_chembl_dag        (1)     ChEMBL API -> bronze -> silver
        |                        async, resumable from checkpoint
        v
compute_fingerprints_dag (2)     silver -> Morgan fingerprints -> S3 fingerprints/
        |                        parallel across cores; samples the 100 sources
        |                        from the molecules that produced a fingerprint
        v
compute_similarity_dag   (3,4)   100 sources vs all -> S3 similarity_by_source/
        |                        Tanimoto, one full table per source molecule
        v
build_top10_dag          (5)     per-source top-10 + tie flag -> S3 top10/
        |                        one table at a time, filtered in Arrow
        v
load_mart_dag            (6,7,8) S3 top10/ -> gold
                                 dim + fact + five views, then validates the
                                 correctness invariants
```

Every result is written to S3, so any stage can be inspected or re-run on its own without recomputing the ones before
it.

A sixth DAG `test_alert_dag`, added for the convenience of alert testing, as it's much more convenient rather than 
forcing another DAG to fail.

---

## Warehouse design

| Layer      | Contents                                                                        | Why                                                        |
|------------|-----------------------------------------------------------------------------------|-------------------------------------------------------------|
| **Bronze** | 1:1 typed copies of ChEMBL tables: chembl_id_lookup, molecule_dictionary, compound_properties, compound_structures | Landing copy in the source's shape - keeps ingestion reproducible and debuggable |
| **Silver** | One cleaned, deduplicated row per molecule                                        | Single source of truth for everything downstream            |
| **Gold**   | `dim_molecule`, `fact_similarity_top10`, 5 views                                  | The data mart the analytical queries run against            |

Data flows **bronze > silver > gold**, never backwards. Fingerprints, similarity scores, and top-10 selection live in 
S3 between silver and gold, because they are too large to be worth landing in Postgres.

- Bronze is separate from silver, bronze mirrors the *source* and silver
mirrors the *domain*. Silver joins the three bronze molecule tables into one row
per molecule and drops anything without a parseable structure, so every downstream
stage doesn't have to re-apply that filter. On this run that drops 23,329
molecules, once.

- Gold is a layer, not views over silver, because it holds a different grain:
one row per *source-target pair*, not per molecule. That data doesn't exist
in silver, it arrives from S3 after similarity is computed. Gold is modelled
for consumption: surrogate keys, a star schema, FKs tying facts to known
molecules. The two tables are physical, the five analytical outputs are plain
**views**, since materialising them over a 1,000-row fact table adds refresh
overhead for no real speedup.

No raw landing zone, as nothing reads from it, bronze is already a faithful copy of
the source, and rebuilding bronze means re-running ingest either way.

**Naming:** `bronze` / `silver` / `gold` rather than `staging` / `core` /
`mart`, so the medallion mapping is visible in every query. Gold is the data
mart, the loading module is still `mart_loader.py`.

**Transaction isolation** stays at Postgres' default **READ COMMITTED**. The
expensive parallelism happens outside the database - fingerprinting fans out
across processes, similarity streams to S3 - leaving ingest tasks writing to
disjoint tables via idempotent upserts. No two transactions read-then-write
the same row, so stricter isolation would only add retries for no benefit.

---

## Repository layout

```
.
├── dags/                 One DAG per pipeline stage + shared default_args
│   └── test_alert_dag.py Fails on purpose: proves the webhook works
├── src/                  All pipeline logic (unit-tested, no Airflow imports)
│   ├── chembl_async.py   Async ingest: concurrent paging, bounded memory
│   ├── chembl_client.py  Synchronous REST client - fallback, used by tests
│   ├── rate_limiter.py   Token-bucket API throttle (sync + async)
│   ├── fingerprints.py   Morgan fingerprints (RDKit)
│   ├── sampling.py       Reservoir sampler - picks the sources during the FP pass
│   ├── source_molecules.py  Parses a SUPPLIED input list of molecules (opt-in)
│   ├── similarity.py     Tanimoto reference impl - local runner + tests
│   ├── top_n.py          Top-10 selection + tie flag
│   ├── mart_loader.py    Builds and loads the gold dim + fact
│   ├── legacy_backfill.py   Optional cx_logp / molecular_species back-fill
│   ├── pivot_view.py     Generates the dynamic pivot view (task 8a)
│   ├── db_utils.py       Bulk upsert + ingest checkpoint/resume
│   ├── s3_utils.py       S3 upload/read/prune + streaming Parquet sink
│   └── config.py         All settings, from environment variables
├── sql/                  One file per medallion layer (00 = one-off migration)
├── tests/                Unit tests + DAG-parse and alerting tests (pytest)
├── scripts/              Offline seed data, local runner, top-10 verifier
├── notifications/        Teams webhook failure alerting
├── assets/               Screenshots used in section 8
├── docker-compose.yaml   Airflow + 2 Postgres instances
├── Dockerfile
├── requirements.txt      Runtime deps (baked into the image)
├── requirements-dev.txt  Test/lint tooling (deliberately not in the image)
└── .env.example          Every setting, documented inline
```

---

## Quick start

**Prerequisites:** Docker Desktop running, AWS credentials for
`s3://de-school-educational-data/final_task/<lastname_firstname>/`, and network
access to `www.ebi.ac.uk`.

```
cp .env.example .env
```

after copying env.example to.env fill out at least these:

```
S3_PREFIX=final_task/<lastname_firstname>    # must be edited
PG_PASSWORD=<something>
POSTGRES_PASSWORD=<something>
AWS_ACCESS_KEY_ID=<access_key>
AWS_SECRET_ACCESS_KEY=<secret_access_key>
AWS_SESSION_TOKEN=<session_token>
AWS_DEFAULT_REGION=eu-central-1
SLACK_WEBHOOK_URL=<your Teams webhook>   # the failure-alert deliverable
CHEMBL_MAX_MOLECULES=1000                # start small; 0 = the whole database
```

Everything else has a working default.

```
mkdir -p logs plugins
docker compose up -d --build
```

First build takes 5-10 minutes (RDKit). Then open <http://localhost:8080>
(`admin` / `admin`), all six DAGs appear there.

---

## Running the pipeline

Unpause all the DAGS and trigger **`ingest_chembl_dag`**. The other four fire automatically
after ingest finishes, one after another. Start with `CHEMBL_MAX_MOLECULES=1000` to confirm
the chain works end to end, then set it to `0` for the full run. Every stage is
memory-bounded, as it had to work with docker RAM 4.

| DAG                        | What dominates                                      | Typical        |
|----------------------------|-----------------------------------------------------|----------------|
| `ingest_chembl_dag`        | **download bandwidth** - ~18 MB per 5,000 molecules | 1-1.5 hr       |
| `compute_fingerprints_dag` | RDKit CPU, parallel across `FP_WORKERS`             | 20-30 min      |
| `compute_similarity_dag`   | vectorized scoring + ~100 streamed Parquet uploads  | 40-50 min      |
| `build_top10_dag`          | S3 download of those ~100 tables, ~13 s each        | 10-20 min      |
| `load_mart_dag`            | ~1,000 fact rows + views                            | under a minute |

**Total: roughly 2-3 hours.**

---

## Data mart and views

**`gold.dim_molecule`** carries ten properties - `chembl_id`, `molecule_type`,
`mw_freebase`, `alogp`, `psa`, `cx_logp`, `molecular_species`, `full_mwt`,
`aromatic_rings`, `heavy_atoms` - and only molecules the fact table
references. Bronze, by contrast, mirrors the source and keeps every field.

**`gold.fact_similarity_top10`** holds source, target, Tanimoto score,
`rank_in_source` (1-10), and `has_duplicates_of_last_largest_score`.
`TRUE` when ties at the rank-10 cutoff score exceed the remaining slots, 
meaning some get cut off arbitrarily and `FALSE` if they all fit.

| View                               | Shows                                                                                                                                       |
|-------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| `vw_avg_similarity_per_source`      | Average similarity per source molecule                                                                                                      |
| `vw_avg_alogp_deviation`            | Average alogp deviation of matches from their source - both signed (direction) and absolute (magnitude)                                     |
| `vw_pivot_10_random_sources`        | Targets × 10 random sources, scores in cells                                                                                                |
| `vw_similarity_with_next_targets`   | Each row plus `next_most_similar_target` (source's `rank_in_source + 1`) and `second_most_similar_target_of_source` (source's rank-2 target) |
| `vw_avg_similarity_grouping`        | Averages at 4 grouping levels via **GROUPING SETS**, no UNION                                                                               |

`vw_similarity_with_next_targets`'s extra columns are anchored to the source
molecule's own ranking, not the target's - walking to the best match and
asking what *that* molecule resembles would need similarity rows for target
molecules as sources, which a top-10 fact table doesn't have.
`vw_avg_similarity_grouping` uses `GROUPING()` rather than `COALESCE` to place
`'TOTAL'`, keeping a rollup-produced NULL distinguishable from a genuine one.

### Which 100 molecules act as sources is controlled by one environment variable.

**Default: sampled at random**, freshly on every run. Silver keeps every molecule with a non-null SMILES, but RDKit 
rejects a few of those as unparseable. Sampling from silver directly can pick one of these, and it
simply disappears downstream - no similarity table, no top-10 rows, no error, just 97 sources instead of 100.

The sample is drawn from the molecules that **produced a fingerprint**, during the pass that produces them, using a 
reservoir sampler `src/sampling.py`, Algorithm R) fed each chunk'ssurviving ids. This adds no extra I/O and guarantees 
every chosen source has a fingerprint. The set is published **once** to `source_molecules.json` and read by all three 
downstream DAGs, so they work from the same 100. `RANDOM_SEED` pins the draw for reproducing a run.

The numbers in [Results](#results) are one recorded run, not a fixture. A re-run reproduces the *shape* - 100 sources,
1,000 fact rows, every invariant holding - over a different set of molecules.

---

## Results

All output below is from one full ChEMBL 37 run.  Samples are truncated to keep this readable - 
**every truncation states the full
row count**, and the correctness checks at the end cover all 1,000 fact rows.
Queries that regenerate each figure are in
[section 10](#queries-to-regenerate-these-results). Each result is a screenshot
of the live `psql` session, with the same output repeated as text under each
*Text output* toggle so the numbers stay searchable.

### Run summary

| Layer   | Object                  | Rows      |
|---------|-------------------------|-----------|
| Bronze  | `chembl_id_lookup`      | 5,478,952 |
| Bronze  | `molecule_dictionary`   | 2,921,148 |
| Bronze  | `compound_properties`   | 2,921,148 |
| Bronze  | `compound_structures`   | 2,897,819 |
| Silver  | `molecule`              | 2,897,819 |
| Gold    | `dim_molecule`          | 1,100     |
| Gold    | `fact_similarity_top10` | 1,000     |


**2,897,819 molecules → 100 sources → 1,000 fact rows → 47 flagged.**

**2,921,148 → 2,897,819 between bronze and silver**: 23,329 molecules lack a parseable structure and get dropped, 
so silver isn't just copying bronze. **1,100 dimension rows, not 1,000**: it holds only deduplicated molecules the
fact table references - 100 sources + 1000 distinct targets − 0 overlap. A molecule in several top-10 lists gets one 
dimension row and many fact rows. Orphan dimension rows: 0.

### `gold.dim_molecule`

5 of 1,100 rows. `cx_logp` and `molecular_species` are left out of this sample
because they're NULL for every row - [why](#the-cx_logp-and-molecular_species-decision).

![gold.dim_molecule - 5 sample rows](assets/2_dim_molecule.png)


### `gold.fact_similarity_top10` - one source, all 10 ranks

`CHEMBL269122` is shown in full because it demonstrates the tie flag:

![gold.fact_similarity_top10 - all 10 ranks for CHEMBL269122](assets/3_fact_top10.png)

**Reading the flag.** Ranks 8-10 all score 0.553571 and are flagged `t`: more
molecules tied at that score than there were slots left, so which three made the
cut was arbitrary. Ranks 1-7 have unique scores and are `f`. The flag marks
"this rank is arbitrary among equals", which is the ambiguity task 5 asks to
surface. Across the run, 47 of 1,000 rows are flagged.

### `vw_avg_similarity_per_source`

Top 5 of 100 sources, plus the distribution across all 100:

![vw_avg_similarity_per_source - top 5 and distribution](assets/4_view_vw_avg_similarity_per_source.png)


### `vw_avg_alogp_deviation`

Top 5 of 100 by absolute deviation. These five all have lipophilic sources whose
neighbours are consistently less lipophilic, so the signed mean is negative; the
absolute mean can't cancel out that way.

![vw_avg_alogp_deviation - top 5 by absolute deviation](assets/5_view_vw_avg_alogp_deviation.png)


### `vw_pivot_10_random_sources`

100 rows × 11 columns (`target_chembl_id` plus one per random source). Shown: 5
rows × the first 4 source columns. The sparsity is expected - a target is
normally in only one source's top 10, so most cells are NULL.

![vw_pivot_10_random_sources - 5 rows and the full column list](assets/6_view_vw_pivot_10_random_sources.png)


### `vw_similarity_with_next_targets`

All 10 rows for `CHEMBL269122`:

![vw_similarity_with_next_targets - all 10 ranks for CHEMBL269122](assets/7_view_vw_similarity_with_next_targets.png)


Both columns behave as intended: `next_most_similar_target` walks one step down
the ranking and is correctly NULL at rank 10 (there is no rank 11), while
`second_most_similar_target_of_source` is constant per source, since it's always
that source's rank-2 molecule.

### `vw_avg_similarity_grouping`

202 rows across the four grouping levels. Two rows from each:

![vw_avg_similarity_grouping - two rows from each of the four grouping levels](assets/8_view_vw_avg_similarity_grouping.png)


`TOTAL` and `UNKNOWN` mark different things. `TOTAL` is a NULL produced by
`GROUPING SETS` rolling a column up; `UNKNOWN` is a genuine NULL in the source
data (a molecule ChEMBL never assigned `aromatic_rings` or `heavy_atoms`). The
`GROUPING()` calls tell them apart - without them both would render as the
same empty cell. The bottom-level row covers all 1,000 pairs, confirming the
rollup loses nothing, and the view uses no UNION:

```sql
SELECT CASE WHEN pg_get_viewdef('gold.vw_avg_similarity_grouping'::regclass) ILIKE '%UNION%'
            THEN 'FAIL' ELSE 'PASS: no UNION/UNION ALL' END;
-- PASS: no UNION/UNION ALL
```

### Correctness invariants

Evaluated over the whole fact table, not the samples above - and **enforced,
not just reported**: `load_mart_dag`'s `validate_mart` task re-runs these
checks at the end of every run and fails the DAG if any breaks.

![Correctness invariants over all 1,000 fact rows](assets/9_invariants.png)

- **0 self-matches** - no molecule is its own neighbour.
- **0 sources with ≠ 10 rows** - every source has a full top 10.
- **0 rank-order violations** - `similarity_score` never increases as
  `rank_in_source` grows, for any source.
- **0 orphan dimension rows** - every dimension row is referenced by the fact
  table, which is what task 6a requires.
- **100 sources** - the mart describes exactly the molecules
  `source_molecules.json` says were searched.
- **47 flagged rows** - ties at the rank-10 cutoff.

The last two are the ones worth automating, because they fail *quietly*: losing
three sources somewhere in the chain produces a tidy 970-row mart that passes
every other check and looks right until someone counts. Two earlier gates make
that impossible rather than merely unlikely - `collect_source_fingerprints`
rejects a sampled source with no fingerprint, and `build_top10` rejects a chosen
source with no similarity table, each naming the molecules involved.

### S3 output

```
s3://de-school-educational-data/final_task/khvtisiashvili_tatia/
├── fingerprints/part-*.parquet                 # one part per 20k molecules
├── source_molecules.json                       # the 100 chosen source molecules
├── source_fingerprints/all.parquet             # their fingerprints (small, reused)
├── similarity_by_source/<chembl_id>.parquet    # one full table per source
└── top10/top10.parquet                         # the hand-off to gold
```
Fingerprints and the full similarity tables are the core outputs, partitioned for scale. The other three exist for
reuse: `source_molecules.json` lets three later DAGs share the *same* 100 molecules instead of resampling and
risking disagreement, `source_fingerprints/all.parquet` saves ~145 batches from each re-scanning `fingerprints/` for 
the same 100 rows and`top10/top10.parquet` makes the mart load re-runnable without recomputing 290 million scores.

---

## Design decisions

### Why the REST API, not the database dump

A dump would need a scheduled fetch to be legitimate; in practice it usually means someone downloading 4 GB by hand 
and the DAG starting from an already-populated database - unre-runnable by anyone else, and stale a month
later. `ingest_chembl_dag` instead runs `@weekly` with `catchup=False` and rebuilds bronze and silver from record zero,
trading bandwidth for repeatability.

### Rate limiting the API calls

The throttle is a real component, not a `sleep`: a **token bucket** in
[`src/rate_limiter.py`](src/rate_limiter.py), shared by sync and async code.
It holds `CHEMBL_RATE_BURST` tokens, refills at `CHEMBL_RATE_LIMIT`/second,
and a request finding it empty waits for the next token.

**Bucket, not minimum interval:** a strict spacer serialises concurrent
fetchers - each coroutine waits out the full interval behind the one before
it, so eight "concurrent" fetchers run one at a time and
`CHEMBL_MAX_CONCURRENCY` does nothing. A regression test now asserts the
burst reaches the limiter. Two more layers back it up: a **semaphore**
bounding requests in flight (also a memory cap, since peak RAM is one wave
of pages), and `tenacity` **backoff** on connection errors, timeouts, and
HTTP 429.

### Async, memory-bounded ingestion

Pages fetch concurrently in **waves**: only `CHEMBL_MAX_CONCURRENCY`
coroutines exist at once, each wave inserted into bronze and freed before
the next starts, so peak memory stays one wave plus one in-flight insert
regardless of dataset size. Fetching is **pipelined against the flush** - the
write runs in a worker thread, so network and database costs overlap instead
of adding. Checkpoints advance only *after* the flush lands, so a retry
resumes near where it stopped, not at offset 0.

### How four tables come from two endpoints

| Table | Comes from |
|----------------|------------|
| `chembl_id_lookup` | `GET /chembl_id_lookup.json` |
| `molecule_dictionary` | top-level fields of `GET /molecule.json` |
| `compound_properties` | nested `molecule_properties` object |
| `compound_structures` | nested `molecule_structures` object |

One `/molecule` call returns three of the four; `split_molecule_record()`
splits it into three bronze rows. Both requests send `only=`, which trims
~15% of the payload. **Nested traversal doesn't work**, so there's no way to
request `canonical_smiles` without the much larger `molfile` - why ingest is
bandwidth-bound. And **`entity_id` must be omitted** on `chembl_id_lookup`,
since naming a field the resource lacks returns HTTP 500; the column is kept
and loads as NULL so bronze still mirrors the source schema.

### Similarity: scoped and streamed, not all-vs-all

Only 100 sources need a top 10, so similarity is **O(sources × N)**, not
**O(N²)** - ~290 million pairs instead of ~8 trillion. Fingerprint parts
stream one at a time with only ~100 source fingerprints resident, each part
scored with one vectorized `BulkTanimotoSimilarity` call per source.

Scoring order is the **transpose of the output layout**: one pass over the
parts yields a 20k-row slice of *every* source's table, never a finished
one. An object per (source, part) would be ~14,500 uploads; buffering 100
complete tables needs ~9 GB. So `ParquetSink` keeps one streaming writer per
source (an S3 multipart upload underneath) and appends each slice as a row
group. Open writers become the constraint at ~5 MB buffer each, so sources
process in `SIM_SOURCE_GROUPS` groups.

`build_top10_dag` reads those files one at a time; each source's file is
complete, so its top 10 comes from that file alone. The file stays an Arrow
table until narrowed: an Arrow k-select finds the cutoff, rows scoring `>=`
it are kept, and only those convert to pandas - so every tied row survives
and the tie flag matches the full table.

### The `cx_logp` and `molecular_species` decision

As of **ChEMBL 37** neither field exists anywhere in the release, not just
in `compound_properties`. They're **kept in `dim_molecule` and load as
NULL**, keeping the mart's shape correct while staying honest that the
source has no values. The API omits the keys, so `dict.get()` yields `None`
with no special-casing, and a future release restoring them needs no code
change.

**The opt-in back-fill.** If real values are wanted, an extract from an older
release fills them in. `load_mart_dag`'s `backfill_legacy_properties` task
looks for `config.LEGACY_PROPERTIES_KEY` (default
`legacy_properties/compound_properties_legacy.parquet`, relative to
`S3_PREFIX`) and runs only if it's there - **a missing extract is a skip, not a
failure**, one HEAD request and a log line, since the pipeline can't depend on
an archive file that is nobody's deliverable. Setting the key to `""` disables
the lookup entirely.

The extract needs three columns - `chembl_id`, `cx_logp`,
`molecular_species` - as Parquet (preferred) or CSV. The key column may also be
named `molecule_chembl_id` or `molregno_chembl_id`; supplying only one of the
two value columns is allowed, the other stays NULL. To produce one, load a
release that still carries them into Postgres and export the join:

```sql
-- run against an older ChEMBL release dump, not this project's warehouse
COPY (
    SELECT m.chembl_id, p.cx_logp, p.molecular_species
      FROM compound_properties p
      JOIN molecule_dictionary m USING (molregno)
     WHERE p.cx_logp IS NOT NULL OR p.molecular_species IS NOT NULL
) TO STDOUT WITH CSV HEADER;
```

```
aws s3 cp compound_properties_legacy.parquet \
  s3://de-school-educational-data/final_task/<lastname_firstname>/legacy_properties/
```

A full-release extract is ~2.4M rows, but only the ~1,100 molecules the fact
table references are wanted, so `read_legacy_properties` filters at the Arrow
level before anything becomes a Python object - the same technique `top_n.py`
uses, and for the same 4 GB reason. The UPDATE is a `COALESCE`, so the archived
value can only turn a NULL into a value and never overwrites a live one, which
matters the day a ChEMBL release restores the columns.

### Re-runnability

Each table DDL opens with `DROP TABLE IF EXISTS`, views are `CREATE OR
REPLACE`, and every insert is an idempotent upsert, so Postgres describes
exactly one run. S3 needed explicit handling: uploads use deterministic
keys, so a shorter re-run leaves higher-numbered parts from the previous run
in place, and the next stage - which lists the whole prefix - reads them
back in as if they belonged to the new run. Nothing errors; results are just
wrong. So each producing stage prunes its own output prefix before writing.

Deleting in a shared bucket is guarded: `delete_prefix` requires a trailing
`/` (so `final_task/ana` can't match `final_task/anastasia/…`) and at least
two path segments, both covered by tests. Date-partitioned paths would avoid
deleting entirely and would suit production better, but the bucket is
shared and a run writes several GB, so partitions would accumulate unpruned
- and nothing is lost, since every S3 artefact is derivable from
`silver.molecule`.

### Performance

Writes use `execute_values` bulk upserts instead of per-row `INSERT`s, a checkpoint table so a transient 5xx
doesn't discard completed work, one cached boto3 client instead of creating one per call, ~100 streaming Parquet
writers instead of ~14,500 individual uploads, and a process pool for fingerprinting. With those in place, ingest
is bound by bytes on the wire: sending `only=` and overlapping fetch with flush gets a 5,000-molecule batch 
down to **8.3 s**.

Two stages avoid **SIGKILL** (exit `-9`) failures that a naive implementation hits. `load_mart` fetches only 
referenced ids and casts to `float8` instead of reading every `silver.molecule` row - psycopg2 maps `NUMERIC` to
`Decimal`, so seven numeric columns across ~2.9M rows would otherwise mean ~20M objects. `build_top10` filters
in Arrow before converting to pandas: reading one ~2.9M-row table into pandas peaks at only ~340 MB per file, but
that memory is never *returned*, since each file creates ~2.9M Python strings scattered across arenas that can't be 
released - RSS climbs 300 → 744 MB over 12 files if done that way. Filtering in Arrow first keeps it flat at ~258 MB.

### Known limitations

1. **Full runs are time-bound, not memory-bound** - every stage is scale-independent, so a lower cap just runs longer.
2. **The pivot view is generated at runtime** - its columns are 10 chembl_ids, so a static view is impossible.
   Ids are validated as alphanumeric before interpolation to prevent SQL injection.
3. **Pruning an output prefix isn't atomic**; a stage failing midway leaves a partial run there, and recovery means 
   re-running that stage.
4. **Deep-offset paging** gets slower server-side; a synchronous cursor-following client is the fallback if a 
   release ever rejects it.
5. **The ChEMBL clients are tested against mocked HTTP**, not a live call - smoke-test with a small cap on first run.
6. **Three columns load as NULL** since the source no longer supplies them: `cx_logp`, `molecular_species`, and 
   `bronze.chembl_id_lookup.entity_id`. Kept so schemas match spec; none feeds similarity, top-N, or the views.
7. **Fingerprinting needs
   `AIRFLOW__CORE__EXECUTE_TASKS_NEW_PYTHON_INTERPRETER`**, since LocalExecutor runs tasks in a daemonic worker and
    Python forbids daemonic processes from creating children. Carry it across if porting these DAGs elsewhere.
8. **There's no raw landing zone**, so rebuilding bronze means re-downloading from ChEMBL.
9. **Ingest is a full refresh**, so the warehouse describes exactly one run rather than a blend - including molecules
   ChEMBL has since withdrawn, which an upsert-only load would keep forever. An incremental load keyed
   on `last_active` is the next step, needing a deletion strategy to stay correct.

---

## Testing

```powershell
docker compose up -d
docker compose exec airflow-scheduler python -m pip install --quiet -r requirements-dev.txt
docker compose exec airflow-scheduler python -m pytest -q
```

Running inside the stack is recommended: the suite uses the exact Python, pandas and RDKit builds the DAGs use,
and Airflow is present so nothing skips. Test tooling isn't baked into the image, so `docker compose down`
loses it. Use `python -m pip`, not `pip` - the shim on the container's `PATH` is root-owned. 
On the host instead: `export PYTHONPATH=$PWD && pytest -q` (on Windows, Smart App Control blocks pandas' 
unsigned `.pyd` files and every pandas import fails at collection, so use the container).

The suite covers async ingest, both rate limiters, bulk upsert and checkpoint/resume, top-N selection and the tie 
flag, fingerprints, similarity, S3 helpers and pruning, the per-source Parquet sink, the pivot view, reservoir 
sampling, supplied-input parsing, the legacy back-fill, the failure alert, and the DAGs themselves. 
Three parts stand out, since they're what a passing unit suite normally misses:

- **The DAGs are parsed, not just the logic they call.** `tests/test_dags.py` builds a `DagBag` and asserts 
  no import errors, that all six DAGs are present, that each stage triggers the next, that no DAG runs concurrently
  with itself, and that **every task has an `on_failure_callback`** - one task without it fails silently in
  exactly the situation the alert exists for.
- **The alert is tested against a failure a green run never produces.** A missing webhook must degrade to a log line,
  and a broken webhook must never mask the original error.
- **The tie flag is tested through both paths** - the pandas selector for every boundary case, then the Arrow prefilter
  on what it alone could get wrong: the tie boundary, the float32 score type, and how many rows survive into pandas.

`pivot_view` and `source_molecules` also have injection tests, since the
pivot view builds SQL from `chembl_id` values. And because the mart's own
invariants would hold just as well for a top-10 that's tidy and wrong,
`scripts/verify_top10.py` re-derives each source's answer from its Parquet
table with a plain full sort - deliberately not the Arrow path - and exits
non-zero on any disagreement:

```powershell
docker compose exec airflow-scheduler python -m scripts.verify_top10          # 5 sources, ~1 min
docker compose exec airflow-scheduler python -m scripts.verify_top10 --all    # all 100, ~20 min
```
