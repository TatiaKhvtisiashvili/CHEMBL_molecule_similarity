"""Client for the ChEMBL web service (https://www.ebi.ac.uk/chembl/api/data).

endpoint mapping
Only one of the four ChEMBL tables exists as a rest endpoint. Verified against the official resource list at
https://chembl.gitbook.io/chembl-interface-documentation/web-services/chembl-data-web-services

    chembl_id_lookup     -> GET /chembl_id_lookup.json      (direct endpoint)
    molecule_dictionary  -> top-level fields of /molecule.json
    compound_properties  -> nested "molecule_properties"  in /molecule.json
    compound_structures  -> nested "molecule_structures"  in /molecule.json

So we call TWO endpoints and split the molecule payload into three bronze
tables client-side.

Pagination follows page_meta.next until it is null:
    {"limit": 20, "next": "...offset=20", "offset": 0,
     "previous": null, "total_count": 2878135}"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import (
    CHEMBL_API_BASE,
    CHEMBL_MAX_MOLECULES,
    CHEMBL_PAGE_LIMIT,
    CHEMBL_RATE_BURST,
    CHEMBL_RATE_LIMIT,
)
from src.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Module-level limiter shared by every request this process makes to ChEMBL.
_rate_limiter = RateLimiter(rate=CHEMBL_RATE_LIMIT, burst=CHEMBL_RATE_BURST)

# Fields we request via the API's `only=` parameter, and the only ones we store.
#
# Verified against the live API on 2026-07-27:
#   * `only=` DOES trim the response -- `only=molecule_chembl_id` returns exactly
#     {"molecule_chembl_id": "..."}. Requesting these 8 top-level fields drops the
#     ~25 we never use (molecule_synonyms, cross_references, atc_classifications,
#     molecule_hierarchy and assorted flags), cutting roughly a third of the bytes
#     on a ~2.9M-record ingest.
#   * Nested traversal does NOT work: `only=molecule_structures__canonical_smiles`
#     still returns the whole molecule_structures object, `molfile` included. That
#     field is the single largest part of the payload and we never store it, but
#     there is no way to exclude it while still getting canonical_smiles.
#   * A request whose `only=` names a field the resource does not expose returns
#     HTTP 500, not a 200 with the field missing -- see ID_LOOKUP_FIELDS below.
#
# (Earlier in the same day every `only=` request returned 500. That turned out to
# be an early symptom of a ChEMBL-wide outage, not a defect in the parameter.)
MOLECULE_FIELDS = ",".join(
    [
        "molecule_chembl_id",
        "molecule_type",
        "pref_name",
        "max_phase",
        "structure_type",
        "chirality",
        "molecule_properties",
        "molecule_structures",
    ]
)

# `entity_id` is deliberately absent here. It exists in the ChEMBL database
# table but is not exposed by the REST resource (a record carries chembl_id,
# entity_type, last_active, resource_url, status), and naming it in `only=` makes
# the API return HTTP 500 rather than omitting it.
# bronze.chembl_id_lookup.entity_id therefore loads as NULL, the column is
# kept so the bronze table still mirrors the source schema.
ID_LOOKUP_FIELDS = ",".join(["chembl_id", "entity_type", "status", "last_active"])

# Fields of the nested molecule_properties object that map to compound_properties.
COMPOUND_PROPERTY_FIELDS = [
    "mw_freebase",
    "alogp",
    "psa",
    "cx_logp",
    "molecular_species",
    "full_mwt",
    "aromatic_rings",
    "heavy_atoms",
]
# cx_logp and molecular_species are required by spec 6a but are NOT
# returned by the ChEMBL 37 API (verified against the live endpoint -- the API
# returns explicit nulls for fields it has, and these are absent entirely).
# They stay in this list so the columns load as NULL, matching the spec, and so
# they populate automatically if a future release restores them.

# Fields of the nested molecule_structures object that map to compound_structures.
COMPOUND_STRUCTURE_FIELDS = ["canonical_smiles", "standard_inchi", "standard_inchi_key"]


class ChemblApiError(Exception):
    """Raised when the ChEMBL API returns a payload we cannot interpret."""


class ChemblRateLimited(Exception):
    """Raised on HTTP 429 so tenacity retries with backoff."""


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout, ChemblRateLimited)),
    reraise=True,
)
def _get(url: str, params: dict) -> dict:
    # GET with client-side rate limiting plus retry/backoff on transient errors.
    _rate_limiter.acquire()  # block if we're over the sustained request rate
    resp = requests.get(url, params=params, timeout=30)
    if resp.status_code == 429:
        raise ChemblRateLimited("ChEMBL API rate limit (HTTP 429)")
    resp.raise_for_status()
    return resp.json()


def _extract_records(payload: dict, resource: str) -> list[dict]:
    # Pull the record list out of a ChEMBL response.

    # The list key varies per resource (`molecules`, `chembl_id_lookups`, ...),
    # so we take the first list-valued key that is not page_meta.
    for key, value in payload.items():
        if key != "page_meta" and isinstance(value, list):
            return value
    raise ChemblApiError(f"Unexpected ChEMBL response shape for {resource}: keys={list(payload.keys())}")


def paginate(resource: str, only: str | None = None, max_records: int = CHEMBL_MAX_MOLECULES) -> Iterator[dict]:
    # Yield records from a ChEMBL resource, following page_meta.next.

    # max_records=0 means no limit (ingest all of ChEMBL); any positive value caps
    # the run, which is useful for smoke tests.
    url = f"{CHEMBL_API_BASE}/{resource}.json"
    params: dict = {"limit": CHEMBL_PAGE_LIMIT, "offset": 0}
    if only:
        params["only"] = only

    fetched = 0
    while True:
        payload = _get(url, params)
        records = _extract_records(payload, resource)
        if not records:
            break

        for record in records:
            yield record
            fetched += 1
            if max_records and fetched >= max_records:
                logger.info("Reached max_records cap (%d) for %s", max_records, resource)
                return

        if not payload.get("page_meta", {}).get("next"):
            break
        params["offset"] += CHEMBL_PAGE_LIMIT

    logger.info("Finished paginating %s: %d records", resource, fetched)


def fetch_chembl_id_lookup(max_records: int = CHEMBL_MAX_MOLECULES) -> Iterator[dict]:
    # Table 1 of 4: chembl_id_lookup (direct endpoint).
    return paginate("chembl_id_lookup", only=ID_LOOKUP_FIELDS, max_records=max_records)


def fetch_molecules(max_records: int = CHEMBL_MAX_MOLECULES) -> Iterator[dict]:
    # Tables 2-4 of 4: one /molecule call carrying molecule_dictionary,
    # compound_properties and compound_structures.
    return paginate("molecule", only=MOLECULE_FIELDS, max_records=max_records)


def split_molecule_record(record: dict) -> tuple[dict, dict, dict]:
    # Split one /molecule record into the three bronze-table row shapes.

    # Returns (molecule_dictionary_row, compound_properties_row, compound_structures_row).
    # Nested objects are None for molecules without properties/structures (e.g. biotherapeutics),
    # so we default to {} and let the columns come through as None.

    chembl_id = record.get("molecule_chembl_id")

    molecule_dictionary_row = {
        "chembl_id": chembl_id,
        "molecule_type": record.get("molecule_type"),
        "pref_name": record.get("pref_name"),
        "max_phase": record.get("max_phase"),
        "structure_type": record.get("structure_type"),
        "chirality": record.get("chirality"),
    }

    properties = record.get("molecule_properties") or {}
    compound_properties_row = {"chembl_id": chembl_id}
    compound_properties_row.update({field: properties.get(field) for field in COMPOUND_PROPERTY_FIELDS})

    structures = record.get("molecule_structures") or {}
    compound_structures_row = {"chembl_id": chembl_id}
    compound_structures_row.update({field: structures.get(field) for field in COMPOUND_STRUCTURE_FIELDS})

    return molecule_dictionary_row, compound_properties_row, compound_structures_row
