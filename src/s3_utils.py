"""Thin, testable wrapper around boto3 S3 operations used across the pipeline."""

from __future__ import annotations

import gzip
import io
import json
import logging
import os
from typing import Any

import boto3
import pandas as pd

logger = logging.getLogger(__name__)

_s3_client = None


def get_s3_client():
    # Cached: boto3.client() re-resolves credentials/config/service-model on
    # every call. The pipeline calls these thousands of times per run
    # (once per S3 object touched); constructing a fresh client each time adds
    # up to real, wasted minutes for no benefit.
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3")
    return _s3_client


def upload_json(bucket: str, key: str, payload: Any, compress: bool = False) -> None:
    """Upload `payload` as JSON. With ``compress=True`` the body is gzipped.

    Level 6 rather than the default 9: on record-shaped JSON with repeated keys
    the ratio is near-identical for a fraction of the CPU. read_json detects the
    gzip magic number, so a caller reads back what it wrote either way.
    """
    client = get_s3_client()
    body = json.dumps(payload).encode("utf-8")
    raw_size = len(body)
    if compress:
        body = gzip.compress(body, compresslevel=6)
        logger.info(
            "Uploaded gzipped JSON to s3://%s/%s (%d -> %d bytes)", bucket, key, raw_size, len(body)
        )
    else:
        logger.info("Uploaded JSON to s3://%s/%s (%d bytes)", bucket, key, raw_size)
    client.put_object(Bucket=bucket, Key=key, Body=body)


def read_json(bucket: str, key: str) -> Any:
    """Read a JSON object previously written by upload_json, gzipped or not."""
    client = get_s3_client()
    obj = client.get_object(Bucket=bucket, Key=key)
    raw = obj["Body"].read()
    if raw[:2] == b"\x1f\x8b":  # gzip magic number
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def upload_parquet(bucket: str, key: str, df: pd.DataFrame) -> None:
    client = get_s3_client()
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    buf.seek(0)
    client.put_object(Bucket=bucket, Key=key, Body=buf.read())
    logger.debug("Uploaded Parquet to s3://%s/%s (%d rows)", bucket, key, len(df))


def read_parquet(bucket: str, key: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet object. `columns` restricts which ones are decoded.

    Parquet is columnar, so a caller that needs two of three columns pays for
    two, build_top10_dag's first pass uses this to skip target_chembl_id,
    which is the bulk of a similarity file's bytes.
    """
    client = get_s3_client()
    obj = client.get_object(Bucket=bucket, Key=key)
    return pd.read_parquet(io.BytesIO(obj["Body"].read()), columns=columns)


def read_parquet_table(bucket: str, key: str, columns: list[str] | None = None):
    """Read a Parquet object as an Arrow table, without converting it to pandas.

    For a caller that keeps only a few rows of a very wide-in-rows file, the
    pandas conversion is the expensive part, not the read: a string column
    becomes one Python object per row, where Arrow holds it as offsets plus one
    contiguous buffer. build_top10_dag reads ~2.9M-row similarity tables and
    keeps 10 rows of each, so it filters at the Arrow level and converts after.
    """
    import pyarrow.parquet as pq  # imported lazily: only this path needs it

    client = get_s3_client()
    obj = client.get_object(Bucket=bucket, Key=key)
    return pq.read_table(io.BytesIO(obj["Body"].read()), columns=columns)


def key_exists(bucket: str, key: str) -> bool:
    """True if `key` is present in `bucket`.

    One HEAD request, used by the optional stages (the supplied source-molecule
    list, the legacy-property back-fill) so that "the file isn't there" is a
    skip rather than an exception the caller has to interpret.
    """
    import botocore.exceptions

    try:
        get_s3_client().head_object(Bucket=bucket, Key=key)
        return True
    except botocore.exceptions.ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return False
        raise  # a permissions or network problem must not look like "absent"


def list_keys(bucket: str, prefix: str) -> list[str]:
    client = get_s3_client()
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


# S3's DeleteObjects API caps each request at 1000 keys.
_DELETE_BATCH = 1000


def delete_prefix(bucket: str, prefix: str) -> int:
    """Delete every object under `prefix`. Returns how many were deleted.

    Producing stages write part files under deterministic keys
    (``fingerprints/part-00007.parquet``), so re-running overwrites part 7 with
    part 7, but nothing removes parts the new run never reaches. A run over a
    smaller dataset leaves the previous run's high-numbered parts in place, and
    the next stage discovers its input with list_keys() over the whole prefix,
    so those orphans get read back in as if they belonged to this run. Pruning
    first makes a stage's output prefix reflect exactly one run.

    The bucket is shared across the whole cohort, so the prefix is validated
    before anything is deleted:

      * it must end in "/", otherwise prefix "final_task/ana" also matches
        "final_task/anastasia/...", i.e. somebody else's submission;
      * it must name at least two path segments, rejecting "" (the entire
        bucket) and "final_task/" (everyone's work).
    """
    if not prefix.endswith("/"):
        raise ValueError(
            f"delete_prefix requires a trailing '/' so it cannot match sibling keys: {prefix!r}"
        )
    if len([seg for seg in prefix.split("/") if seg]) < 2:
        raise ValueError(f"delete_prefix refuses to delete a top-level prefix: {prefix!r}")

    client = get_s3_client()
    deleted = 0
    batch: list[dict[str, str]] = []

    def _flush() -> None:
        nonlocal deleted, batch
        if not batch:  # delete_objects rejects an empty Objects list
            return
        client.delete_objects(Bucket=bucket, Delete={"Objects": batch})
        deleted += len(batch)
        batch = []

    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            batch.append({"Key": obj["Key"]})
            if len(batch) == _DELETE_BATCH:
                _flush()
    _flush()

    logger.info("Pruned %d stale object(s) under s3://%s/%s", deleted, bucket, prefix)
    return deleted


_arrow_fs = None


def get_arrow_s3fs():
    """Cached pyarrow S3 filesystem, used only where a *streaming* write is needed.

    boto3 has no append and S3 has no partial write, so put_object can only
    upload an object that is already complete in memory. pyarrow's filesystem
    exposes an output stream backed by a multipart upload, which is what lets
    ParquetSink keep many files open at once without buffering any of them whole.
    Region is passed explicitly; otherwise pyarrow spends a request per
    filesystem resolving the bucket's region.
    """
    global _arrow_fs
    if _arrow_fs is None:
        import pyarrow.fs as pafs  # imported lazily: only this path needs it

        # Closing a group of writers flushes their final multipart chunks at the
        # same moment, which saturates a domestic uplink, pyarrow's default
        # request timeout is short enough that an UploadPart then dies with
        # curlCode 28 and takes the whole task with it. Generous timeouts plus
        # retries turn that into a pause instead of a failure.
        kwargs = {
            "region": os.environ.get("AWS_DEFAULT_REGION") or None,
            "connect_timeout": 30,
            "request_timeout": 300,
        }
        try:
            kwargs["retry_strategy"] = pafs.AwsStandardS3RetryStrategy(max_attempts=10)
        except AttributeError:  # older pyarrow: keep the timeouts, skip the strategy
            logger.warning("pyarrow has no AwsStandardS3RetryStrategy; relying on timeouts alone")

        try:
            _arrow_fs = pafs.S3FileSystem(**kwargs)
        except TypeError:  # older pyarrow without the timeout keywords
            logger.warning("pyarrow S3FileSystem rejected timeout options; falling back to defaults")
            _arrow_fs = pafs.S3FileSystem(region=kwargs["region"])
    return _arrow_fs


class ParquetSink:
    """Write many Parquet files at once, one open writer per key.

    Some outputs are produced in the wrong order to write them one at a time.
    compute_similarity_dag scores a batch of ~20k target molecules against all
    ~100 sources at once, so every batch yields a slice of *every* source's
    table, but the spec wants one file per source molecule, complete. The
    three ways to reconcile that:
      * one object per (source, batch): ~14,500 uploads, which was the original
        design and the single largest cost in the pipeline;
      * buffer each source's table until complete: ~100 x 2.9M rows, about 9 GB,
        which does not fit;
      * keep one streaming writer open per source and append row groups as they
        are produced, this class.

    Peak memory is one in-flight multipart buffer (~5 MB) per open file, so ~0.5
    GB for 100 sources, and every input part is read exactly once. Each
    write_table() call becomes one row group, which also keeps the dictionary of
    target ids per row group small enough to index with 2-byte offsets.

    `filesystem` defaults to S3; tests pass a LocalFileSystem.
    """

    def __init__(self, bucket: str, schema, compression: str = "zstd", filesystem=None) -> None:
        self._bucket = bucket
        self._schema = schema
        self._compression = compression
        self._fs = filesystem if filesystem is not None else get_arrow_s3fs()
        self._writers: dict[str, Any] = {}

    def __enter__(self) -> ParquetSink:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._writers)

    def write(self, key: str, table) -> None:
        """Append `table` to the object at `key` as a new row group."""
        import pyarrow.parquet as pq

        writer = self._writers.get(key)
        if writer is None:
            writer = pq.ParquetWriter(
                f"{self._bucket}/{key}",
                self._schema,
                filesystem=self._fs,
                compression=self._compression,
            )
            self._writers[key] = writer
        writer.write_table(table)

    def close(self) -> None:
        """Close every writer, then raise if any failed.

        An unclosed writer means an abandoned multipart upload and a file with no
        footer, so all of them are attempted even after one fails.
        """
        failures = []
        for key, writer in self._writers.items():
            try:
                writer.close()
            except Exception as exc:  # noqa: BLE001 - re-raised below, after the rest are closed
                failures.append(f"{key}: {exc}")
        count = len(self._writers)
        self._writers.clear()
        if failures:
            raise OSError(f"Failed to close {len(failures)} of {count} Parquet writer(s): {failures}")
        logger.info("Closed %d Parquet writer(s) under s3://%s", count, self._bucket)
