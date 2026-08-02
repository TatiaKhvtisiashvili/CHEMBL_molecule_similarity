"""Central configuration, read from environment variables, some things are hard coded.

docker-compose forwards every declared variable, including ones that are unset
or blank in .env: `FOO: ${FOO}` with no value yields "" rather than leaving the
variable absent. `os.environ.get("FOO", "0")` then returns "" -- not the default
-- and int("") raises ValueError at import time, so a single blank line in .env
crashes every task before it does any work. These helpers treat blank exactly
like absent.
"""

import os

def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_int_opt(name: str) -> int | None:
    """Same blank-is-absent rule, but with no default: None means "not set"."""
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


# S3
S3_BUCKET = _env_str("S3_BUCKET", "de-school-educational-data")
S3_PREFIX = _env_str("S3_PREFIX", "final_task/surname_name")
# no supplied molecule list exists in the bucket, so the
# pipeline always samples its own 100 sources (see src/sampling.py).
SOURCE_MOLECULES_KEY = ""
SOURCE_MOLECULES_BUCKET = S3_BUCKET

# ChEMBL 37 carries neither column, so both load as NULL.
# load_mart_dag skips the back-fill when no extract exists at this key.
LEGACY_PROPERTIES_KEY = "legacy_properties/compound_properties_legacy.parquet"

# ChEMBL
CHEMBL_API_BASE = _env_str("CHEMBL_API_BASE", "https://www.ebi.ac.uk/chembl/api/data")
CHEMBL_PAGE_LIMIT = _env_int("CHEMBL_PAGE_LIMIT", 1000)
CHEMBL_MAX_MOLECULES = _env_int("CHEMBL_MAX_MOLECULES", 0)  # 0 = no limit (full ChEMBL)
CHEMBL_RATE_LIMIT = _env_float("CHEMBL_RATE_LIMIT", 3)  # sustained requests/second to the ChEMBL API
CHEMBL_RATE_BURST = _env_int("CHEMBL_RATE_BURST", 5)  # max burst before throttling kicks in
CHEMBL_MAX_CONCURRENCY = _env_int("CHEMBL_MAX_CONCURRENCY", 8)  # max in-flight async requests

# Fingerprints
FP_RADIUS = _env_int("FP_RADIUS", 2)
FP_N_BITS = _env_int("FP_N_BITS", 2048)

# Top-N
TOP_N = _env_int("TOP_N", 10)
N_SOURCE_MOLECULES = _env_int("N_SOURCE_MOLECULES", 100)
# Unset (the default) = a fresh sample of source molecules on every run.
# can be set to a specific integer to reproduce one specific run.
RANDOM_SEED = _env_int_opt("RANDOM_SEED")

# Postgres DWH and notifications are deliberately NOT configured here.
#   - Every task reaches Postgres through the Airflow connection `postgres_dwh`,
#     provisioned from AIRFLOW_CONN_POSTGRES_DWH in docker-compose.yaml. The
#     PG_* variables in .env feed that connection string and the postgres-dwh
#     container; no Python module reads them, so mirroring them here would only
#     create a second place to change and a chance for the two to disagree.
#   - The failure webhook is read at alert time from the Airflow Variable
#     `slack_webhook_url` (see notifications/alerts.py), so it can be rotated in
#     the UI without a restart.
# S3 credentials are likewise left to boto3's standard AWS_* environment chain,
# which handles AWS_SESSION_TOKEN correctly for the temporary credentials the
# school issues.


def s3_path(*parts: str) -> str:
    # Build  s3:// path under the mandated final_task/<surname_name> prefix.
    return "/".join([f"s3://{S3_BUCKET}", S3_PREFIX, *parts])
