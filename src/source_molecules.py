"""Reading a SUPPLIED list of source molecules (the "given input set").

The overall goal is finding the top-10 matches "for a
given input set of molecules", and the brief links an S3 bucket described as
holding input files. No such molecule list was present under ``final_task/`` when
this pipeline was built, so the 100 sources are drawn at random from the
molecules that have a fingerprint (see ``src/sampling.py``).

If wanted to search a supplied list instead, set ``SOURCE_MOLECULES_KEY`` in ``src/config.py``
to the object's key and ``SOURCE_MOLECULES_BUCKET`` to the bucket holding it.
Left empty (the default), the pipeline samples 100 molecules at random. Everything
downstream is unchanged, because both paths publish the same
``source_molecules.json`` that the later DAGs read.

Accepted formats, so a supplied file works whatever shape it arrives in:

    ["CHEMBL25", "CHEMBL59"]                     JSON list
    {"chembl_ids": ["CHEMBL25", ...]}            JSON object with a list value
    [{"chembl_id": "CHEMBL25"}, ...]             JSON list of records
    CHEMBL25\\nCHEMBL59                           one id per line
    chembl_id,name\\nCHEMBL25,aspirin             CSV with a chembl_id column
"""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)

# Keys that may carry the id inside a JSON object or record.
_ID_KEYS = ("chembl_id", "molecule_chembl_id", "chembl_ids", "molecules", "source_chembl_id")


def _clean(ids: Iterable[Any]) -> list[str]:
    """Normalise, validate and de-duplicate ids, returning them sorted.

    Ids are checked to be alphanumeric here rather than at the point of use: they
    end up as generated SQL column names in the task 8a pivot view, so a supplied
    file is untrusted input reaching a code path that builds DDL.
    """
    seen: set[str] = set()
    for raw in ids:
        if raw is None:
            continue
        value = str(raw).strip()
        if not value:
            continue
        if not value.replace("_", "").isalnum():
            raise ValueError(f"Unsafe or malformed chembl_id in supplied source list: {value!r}")
        seen.add(value)
    if not seen:
        raise ValueError("Supplied source molecule list contains no usable chembl_ids")
    return sorted(seen)


def _from_json(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            records = []
            for row in payload:
                value = next((row[k] for k in _ID_KEYS if k in row), None)
                if value is None:
                    raise ValueError(f"JSON record has no recognisable id field: {sorted(row)[:5]}")
                records.append(value)
            return records
        return payload
    if isinstance(payload, dict):
        for key in _ID_KEYS:
            if isinstance(payload.get(key), list):
                return payload[key]
        # Fall back to the first list-valued key, same rule the ChEMBL client uses.
        for value in payload.values():
            if isinstance(value, list):
                return value
    raise ValueError(f"Unrecognised JSON shape for a source molecule list: {type(payload).__name__}")


def _from_text(text: str) -> list[str]:
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if r and any(cell.strip() for cell in r)]
    if not rows:
        return []

    header = [cell.strip().lower() for cell in rows[0]]
    column = next((i for i, name in enumerate(header) if name in _ID_KEYS), None)
    if column is not None:
        return [r[column] for r in rows[1:] if len(r) > column]
    # No header we recognise: treat the first column of every row as the id.
    return [r[0] for r in rows]


def parse_source_molecules(raw: bytes, key: str = "") -> list[str]:
    """Parse a supplied source-molecule file into a sorted, validated id list."""
    text = raw.decode("utf-8-sig").strip()
    if not text:
        raise ValueError(f"Supplied source molecule file is empty: {key!r}")

    looks_like_json = key.lower().endswith(".json") or text[0] in "[{"
    if looks_like_json:
        try:
            return _clean(_from_json(json.loads(text)))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Supplied source molecule file is not valid JSON: {key!r} ({exc})") from exc
    return _clean(_from_text(text))


def load_supplied_sources(bucket: str, key: str) -> list[str]:
    """Download and parse the supplied source molecule list from S3."""
    from src.s3_utils import get_s3_client

    obj = get_s3_client().get_object(Bucket=bucket, Key=key)
    ids = parse_source_molecules(obj["Body"].read(), key)
    logger.info("Loaded %d supplied source molecule(s) from s3://%s/%s", len(ids), bucket, key)
    return ids
