import logging
from urllib.parse import quote

import pytest
from fsspec.implementations.memory import MemoryFileSystem

from dlt_filesystem.error import MissingConnectorOption, UnknownConnectorOption
from dlt_filesystem.staging import (
    RemoteObject,
    RemoteObjectNotFoundError,
    RemoteObjectSizeError,
    _filesystem_for,
    materialize_remote_object,
)


class _IsolatedMemoryFileSystem(MemoryFileSystem):
    """Keep staging-test objects out of fsspec's process-global memory store."""

    def __init__(self) -> None:
        super().__init__()
        # `store` and `pseudo_dirs` are class attributes on `MemoryFileSystem`, and a
        # subclass inherits the very same objects, so a subclass alone isolates nothing
        # and this fixture's `clear()` would empty the store every other memory
        # filesystem in the process is reading from. fsspec 2026.9.0 does this through
        # `global_store=False`, which the supported floor of `fsspec>=2024.6` cannot
        # reach, so the instance replaces both attributes itself.
        self.store = {}
        self.pseudo_dirs = [""]


@pytest.fixture
def memory_filesystem():
    filesystem = _IsolatedMemoryFileSystem()
    filesystem.store.clear()
    filesystem.pipe_file("bucket/path/database.duckdb", b"database bytes")
    yield filesystem
    filesystem.store.clear()


def test_isolated_filesystem_leaves_the_process_global_store_alone():
    """The fixture's `clear()` must not reach objects another test module wrote.

    `tests/warehouse/filesystem/test_remote.py` writes its fixtures into the shared
    memory store at import time, so a clear that reaches it turns every later case
    there into `NoFilesFoundError`.
    """
    shared = MemoryFileSystem()
    shared.pipe_file("/another-module-fixture", b"payload")
    try:
        isolated = _IsolatedMemoryFileSystem()
        isolated.store.clear()

        assert shared.cat_file("/another-module-fixture") == b"payload"
    finally:
        shared.rm_file("/another-module-fixture")


def _remote() -> RemoteObject:
    return RemoteObject.from_uri(
        "s3://bucket/path/database.duckdb"
        "?access_key_id=access&secret_access_key=do-not-log"
    )


def test_remote_object_rejects_a_scheme_it_cannot_stage():
    with pytest.raises(ValueError, match="Unsupported storage scheme 'sftp'"):
        RemoteObject.from_uri("sftp://host/path/database.duckdb")


def test_filesystem_for_serves_an_s3_compatible_alias_through_s3fs():
    """R2 is S3-compatible, so its objects are staged with the S3 client."""
    from s3fs import S3FileSystem

    remote = RemoteObject.from_uri(
        "r2://bucket/path/database.duckdb"
        "?access_key_id=access&secret_access_key=secret"
        "&endpoint_url=https://account.r2.cloudflarestorage.com"
        "&region=auto"
    )

    assert remote.backend == "s3"
    filesystem = _filesystem_for(remote)
    assert isinstance(filesystem, S3FileSystem)
    assert filesystem.client_kwargs["region_name"] == "auto"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", {"use_listings_cache": False}),
        (
            "?endpoint_url=http://localhost:9000&region=eu-west-1",
            {
                "use_listings_cache": False,
                "endpoint_url": "http://localhost:9000",
                "client_kwargs": {"region_name": "eu-west-1"},
            },
        ),
    ],
)
def test_filesystem_for_leaves_s3_keys_to_the_default_chain(mocker, query, expected):
    filesystem = mocker.patch("s3fs.S3FileSystem")
    _filesystem_for(RemoteObject.from_uri(f"s3://bucket/path/database.duckdb{query}"))
    filesystem.assert_called_once_with(**expected)


@pytest.mark.parametrize(
    ("uri", "missing"),
    [
        ("s3://bucket/path/database.duckdb?access_key_id=", "access_key_id"),
        (
            "s3://bucket/path/database.duckdb"
            "?access_key_id=&endpoint_url=http://localhost:9000",
            "access_key_id",
        ),
        ("s3://bucket/path/database.duckdb?access_key_id=KEY", "secret_access_key"),
        ("s3://bucket/path/database.duckdb?endpoint_url=", "endpoint_url"),
        (
            "s3://bucket/path/database.duckdb"
            "?aws_access_key_id=KEY&aws_secret_access_key=SECRET",
            "access_key_id",
        ),
        ("r2://bucket/path/database.duckdb", "access_key_id"),
        (
            "r2://bucket/path/database.duckdb"
            "?endpoint_url=https://account.r2.cloudflarestorage.com",
            "access_key_id",
        ),
    ],
)
def test_filesystem_for_refuses_blank_partial_and_keyless_r2_credentials(uri, missing):
    with pytest.raises(MissingConnectorOption, match=f"^{missing} is required"):
        _filesystem_for(RemoteObject.from_uri(uri))


@pytest.mark.parametrize(
    ("query", "unknown"),
    [
        ("endpont_url=http://localhost:4566", "endpont_url"),
        ("region=eu-west-1&regoin=eu-west-1", "regoin"),
    ],
)
def test_filesystem_for_refuses_an_unknown_s3_option_without_keys(query, unknown):
    with pytest.raises(UnknownConnectorOption, match=rf"option\(s\) {unknown}\. "):
        _filesystem_for(
            RemoteObject.from_uri(f"s3://bucket/path/database.duckdb?{query}")
        )


@pytest.mark.parametrize(
    ("query", "unknown"),
    [
        ("endpont_url=http://x:1", "endpont_url"),
        ("session_token=TOKEN", "session_token"),
        ("aws_session_token=TOKEN", "aws_session_token"),
        ("foo=bar", "foo"),
    ],
)
def test_filesystem_for_refuses_an_unknown_s3_option_beside_both_keys(query, unknown):
    with pytest.raises(
        UnknownConnectorOption, match=rf"option\(s\) {unknown}\. With keys"
    ):
        _filesystem_for(
            RemoteObject.from_uri(
                "s3://bucket/path/database.duckdb"
                f"?access_key_id=KEY&secret_access_key=SECRET&{query}"
            )
        )


def test_filesystem_for_refuses_a_blank_s3_endpoint_beside_both_keys():
    with pytest.raises(MissingConnectorOption, match="^endpoint_url is required"):
        _filesystem_for(
            RemoteObject.from_uri(
                "s3://bucket/path/database.duckdb"
                "?access_key_id=KEY&secret_access_key=SECRET&endpoint_url="
            )
        )


def test_filesystem_for_passes_s3_keys_with_endpoint_and_region(mocker):
    filesystem = mocker.patch("s3fs.S3FileSystem")
    _filesystem_for(
        RemoteObject.from_uri(
            "s3://bucket/path/database.duckdb?access_key_id=KEY"
            "&secret_access_key=SECRET&endpoint_url=http://localhost:9000"
            "&region=eu-west-1"
        )
    )
    filesystem.assert_called_once_with(
        use_listings_cache=False,
        key="KEY",
        secret="SECRET",  # noqa: S106
        endpoint_url="http://localhost:9000",
        client_kwargs={"region_name": "eu-west-1"},
    )


def test_filesystem_for_keeps_r2_strict_and_unchecked(mocker):
    """R2 records no option names, so it keeps the both-keys rule and its options
    go unchecked, as before."""
    filesystem = mocker.patch("s3fs.S3FileSystem")
    _filesystem_for(
        RemoteObject.from_uri(
            "r2://bucket/path/database.duckdb"
            "?access_key_id=KEY&secret_access_key=SECRET&foo=bar"
        )
    )
    filesystem.assert_called_once_with(
        use_listings_cache=False,
        key="KEY",
        secret="SECRET",  # noqa: S106
    )


def test_remote_object_records_named_options_for_s3_only():
    assert RemoteObject.from_uri(
        "s3://bucket/object?access_key_id=&region=x"
    ).named_options == {"access_key_id", "region"}
    assert RemoteObject.from_uri("r2://bucket/object?region=x").named_options is None


def test_filesystem_for_preserves_azure_connection_string(mocker):
    connection_string = "AccountName=account;AccountKey=do-not-log"
    filesystem = mocker.patch("adlfs.AzureBlobFileSystem")
    remote = RemoteObject.from_uri(
        "az://container/path/database.duckdb"
        f"?connection_string={quote(connection_string, safe='')}"
    )

    assert remote.backend == "az"
    _filesystem_for(remote)

    filesystem.assert_called_once_with(
        account_name=None,
        connection_string=connection_string,
    )


def test_materialize_remote_object_lives_for_context_and_is_removed(
    tmp_path, memory_filesystem, mocker, caplog
):
    mocker.patch(
        "dlt_filesystem.staging._filesystem_for", return_value=memory_filesystem
    )

    with caplog.at_level(logging.INFO, logger="dlt_filesystem.staging"):
        with materialize_remote_object(
            _remote(), filename="database", staging_root=tmp_path
        ) as local_path:
            assert local_path.exists()
            assert local_path.read_bytes() == b"database bytes"
            assert local_path.parent.parent == tmp_path

    assert not local_path.exists()
    assert list(tmp_path.iterdir()) == []
    assert "s3://bucket/path/database.duckdb" in caplog.text
    assert "do-not-log" not in caplog.text


def test_materialize_remote_object_cleans_up_when_consumer_fails(
    tmp_path, memory_filesystem, mocker
):
    mocker.patch(
        "dlt_filesystem.staging._filesystem_for", return_value=memory_filesystem
    )

    with pytest.raises(RuntimeError, match="extract failed"):
        with materialize_remote_object(
            _remote(), filename="database", staging_root=tmp_path
        ) as local_path:
            assert local_path.exists()
            raise RuntimeError("extract failed")

    assert list(tmp_path.iterdir()) == []


def test_materialize_remote_object_reports_missing_object_without_credentials(
    tmp_path, memory_filesystem, mocker
):
    mocker.patch(
        "dlt_filesystem.staging._filesystem_for", return_value=memory_filesystem
    )
    remote = RemoteObject.from_uri(
        "s3://bucket/path/missing.duckdb"
        "?access_key_id=access&secret_access_key=do-not-report"
    )

    with pytest.raises(RemoteObjectNotFoundError) as excinfo:
        with materialize_remote_object(
            remote, filename="database", staging_root=tmp_path
        ):
            pass

    assert "s3://bucket/path/missing.duckdb" in str(excinfo.value)
    assert "do-not-report" not in str(excinfo.value)
    assert list(tmp_path.iterdir()) == []


def test_materialize_remote_object_rejects_short_read(
    tmp_path, memory_filesystem, mocker
):
    mocker.patch(
        "dlt_filesystem.staging._filesystem_for", return_value=memory_filesystem
    )
    mocker.patch.object(
        memory_filesystem,
        "info",
        return_value={"name": "database.duckdb", "size": 99, "type": "file"},
    )

    with pytest.raises(RemoteObjectSizeError, match="expected 99 bytes"):
        with materialize_remote_object(
            _remote(), filename="database", staging_root=tmp_path
        ):
            pass

    assert list(tmp_path.iterdir()) == []


def test_materialize_remote_object_checks_available_disk_before_download(
    tmp_path, memory_filesystem, mocker
):
    mocker.patch(
        "dlt_filesystem.staging._filesystem_for", return_value=memory_filesystem
    )
    mocker.patch(
        "dlt_filesystem.staging.shutil.disk_usage",
        return_value=mocker.Mock(free=1),
    )
    open_spy = mocker.spy(memory_filesystem, "open")

    with pytest.raises(OSError, match="Not enough local disk space"):
        with materialize_remote_object(
            _remote(), filename="database", staging_root=tmp_path
        ):
            pass

    open_spy.assert_not_called()
    assert list(tmp_path.iterdir()) == []
