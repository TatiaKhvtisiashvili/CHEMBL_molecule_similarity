"""S3 helper tests. boto3 is mocked -- no AWS credentials or network required."""

import io
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyarrow.fs import LocalFileSystem

from src.s3_utils import (
    ParquetSink,
    delete_prefix,
    key_exists,
    list_keys,
    read_parquet,
    read_parquet_table,
    upload_json,
    upload_parquet,
)

_SINK_SCHEMA = pa.schema(
    [("source_chembl_id", pa.string()), ("target_chembl_id", pa.string()), ("tanimoto_score", pa.float32())]
)


def _slice(source: str, targets: list[str], scores: list[float]) -> pa.Table:
    return pa.Table.from_pydict(
        {"source_chembl_id": [source] * len(targets), "target_chembl_id": targets, "tanimoto_score": scores},
        schema=_SINK_SCHEMA,
    )


def _client_listing(*pages):
    """A mock S3 client whose paginator yields the given list_objects_v2 pages."""
    client = MagicMock()
    paginator = MagicMock()
    paginator.paginate.return_value = list(pages)
    client.get_paginator.return_value = paginator
    return client


def _client_error(code: str):
    import botocore.exceptions

    return botocore.exceptions.ClientError({"Error": {"Code": code}}, "HeadObject")


@patch("src.s3_utils.get_s3_client")
def test_key_exists_reports_presence_for_every_absent_code(mock_client):
    client = MagicMock()
    mock_client.return_value = client
    assert key_exists("bucket", "some/key.parquet") is True
    client.head_object.assert_called_once_with(Bucket="bucket", Key="some/key.parquet")

    # S3 reports "not there" under three different codes depending on whether the
    # caller has ListBucket; all three must mean the same thing to the caller.
    for code in ("404", "NoSuchKey", "NotFound"):
        client = MagicMock()
        client.head_object.side_effect = _client_error(code)
        mock_client.return_value = client
        assert key_exists("bucket", "missing.parquet") is False, code


@patch("src.s3_utils.get_s3_client")
def test_uploads_land_at_the_requested_key_and_survive_a_roundtrip(mock_client):
    client = MagicMock()
    mock_client.return_value = client

    upload_json("bucket", "key.json", {"a": 1})
    kwargs = client.put_object.call_args.kwargs
    assert (kwargs["Bucket"], kwargs["Key"]) == ("bucket", "key.json")
    assert b'"a": 1' in kwargs["Body"]

    df = pd.DataFrame({"chembl_id": ["A", "B"], "score": [0.9, 0.8]})
    upload_parquet("bucket", "key.parquet", df)
    body = client.put_object.call_args.kwargs["Body"]
    pd.testing.assert_frame_equal(pd.read_parquet(io.BytesIO(body)), df)


@patch("src.s3_utils.get_s3_client")
def test_read_parquet_table_returns_arrow_table(mock_client):
    # build_top10_dag filters at the Arrow level, so this must NOT come back as a
    # DataFrame: converting the whole table is the cost the caller is avoiding.
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [0.5, 0.25]})
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    client = MagicMock()
    client.get_object.return_value = {"Body": io.BytesIO(buf.getvalue())}
    mock_client.return_value = client

    table = read_parquet_table("bucket", "k", columns=["b", "c"])
    assert isinstance(table, pa.Table)
    assert table.column_names == ["b", "c"]
    assert table.num_rows == 2


@patch("src.s3_utils.get_s3_client")
def test_read_parquet_passes_columns_through(mock_client):
    # Parquet is columnar, so a caller asking for a subset must not silently get
    # the whole file back -- that is the saving the similarity stages rely on.
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [0.5, 0.25]})
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    client = MagicMock()
    client.get_object.side_effect = lambda **kw: {"Body": io.BytesIO(buf.getvalue())}
    mock_client.return_value = client

    assert list(read_parquet("bucket", "k", columns=["a", "c"]).columns) == ["a", "c"]
    pd.testing.assert_frame_equal(read_parquet("bucket", "k"), df)


@patch("src.s3_utils.get_s3_client")
def test_list_keys_paginates(mock_client):
    client = MagicMock()
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"Contents": [{"Key": "a"}, {"Key": "b"}]},
        {"Contents": [{"Key": "c"}]},
        {},  # empty page
    ]
    client.get_paginator.return_value = paginator
    mock_client.return_value = client
    assert list_keys("bucket", "prefix/") == ["a", "b", "c"]


def test_parquet_sink_interleaved_writes_land_in_one_file_per_key(tmp_path):
    # The real caller writes a slice of EVERY source per fingerprint part, so the
    # writes arrive interleaved and each file is built from several row groups.
    with ParquetSink(str(tmp_path), _SINK_SCHEMA, filesystem=LocalFileSystem()) as sink:
        sink.write("A.parquet", _slice("A", ["t1", "t2"], [0.9, 0.8]))
        sink.write("B.parquet", _slice("B", ["t1"], [0.5]))
        sink.write("A.parquet", _slice("A", ["t3"], [0.7]))  # second row group for A
        assert len(sink) == 2

    a = pq.read_table(tmp_path / "A.parquet")
    assert a.num_rows == 3
    assert pq.ParquetFile(tmp_path / "A.parquet").num_row_groups == 2  # one per write
    assert a.column("target_chembl_id").to_pylist() == ["t1", "t2", "t3"]
    assert a.column("tanimoto_score").to_pylist() == pytest.approx([0.9, 0.8, 0.7])
    assert pq.read_table(tmp_path / "B.parquet").num_rows == 1


def test_parquet_sink_close_reports_failures_but_closes_everything(tmp_path):
    sink = ParquetSink(str(tmp_path), _SINK_SCHEMA, filesystem=LocalFileSystem())
    good, bad = MagicMock(), MagicMock()
    bad.close.side_effect = OSError("multipart upload aborted")
    sink._writers = {"good.parquet": good, "bad.parquet": bad}

    with pytest.raises(IOError, match="bad.parquet"):
        sink.close()
    # The healthy writer must still be closed, or its upload is abandoned too.
    good.close.assert_called_once()
    assert len(sink) == 0


@patch("src.s3_utils.get_s3_client")
def test_delete_prefix_removes_every_listed_key(mock_client):
    client = _client_listing(
        {"Contents": [{"Key": "p/n/a"}, {"Key": "p/n/b"}]},
        {"Contents": [{"Key": "p/n/c"}]},
        {},  # empty page
    )
    mock_client.return_value = client

    assert delete_prefix("bucket", "p/n/") == 3
    client.delete_objects.assert_called_once_with(
        Bucket="bucket",
        Delete={"Objects": [{"Key": "p/n/a"}, {"Key": "p/n/b"}, {"Key": "p/n/c"}]},
    )


@patch("src.s3_utils.get_s3_client")
def test_delete_prefix_on_empty_prefix_issues_no_delete_call(mock_client):
    # delete_objects rejects an empty Objects list, so a first run over a clean
    # prefix must not call it at all.
    client = _client_listing({})
    mock_client.return_value = client

    assert delete_prefix("bucket", "p/n/") == 0
    client.delete_objects.assert_not_called()


@patch("src.s3_utils.get_s3_client")
def test_delete_prefix_batches_at_the_1000_key_api_limit(mock_client):
    client = _client_listing({"Contents": [{"Key": f"p/n/{i}"} for i in range(2500)]})
    mock_client.return_value = client

    assert delete_prefix("bucket", "p/n/") == 2500
    sizes = [len(c.kwargs["Delete"]["Objects"]) for c in client.delete_objects.call_args_list]
    assert sizes == [1000, 1000, 500]


@patch("src.s3_utils.get_s3_client")
def test_delete_prefix_refuses_dangerous_prefixes(mock_client):
    # The bucket is shared across the cohort: a missing trailing slash or a
    # too-short prefix must fail loudly rather than delete someone else's work.
    dangerous = [
        "",                         # the entire bucket
        "final_task/",              # every student's submission
        "final_task",               # ditto, and no trailing slash
        "final_task/surname_name",  # would also match final_task/surname_nameXYZ
    ]
    client = _client_listing({"Contents": [{"Key": "anything"}]})
    mock_client.return_value = client

    for prefix in dangerous:
        with pytest.raises(ValueError):
            delete_prefix("bucket", prefix)
    client.delete_objects.assert_not_called()
