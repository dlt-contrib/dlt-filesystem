"""Tests for the S3, GCS and Azure blob destinations in ``target/remote.py``.

None of these need a cloud account or a container. The write-through tests swap the
protocol's fsspec backend for an in-memory filesystem that records the arguments
dlt constructs it with, so a real pipeline lands real rows while the test checks
that each URI option reached the backend under the name it expects.
"""

import base64
import inspect
import io
import json
import os
from functools import partial
from pathlib import Path
from urllib.parse import parse_qs, quote

import dlt
import pytest
from dlt.common.configuration.exceptions import ConfigFieldMissingException
from dlt.common.configuration.specs import (
    AwsCredentials,
    AzureCredentials,
    AzureServicePrincipalCredentials,
    GcpOAuthCredentials,
    GcpServiceAccountCredentials,
)
from dlt.common.configuration.specs.gcp_credentials import GcpDefaultCredentials
from dlt.common.destination.reference import Destination
from dlt.destinations.impl.filesystem.filesystem import FilesystemClient
from fsspec.implementations.memory import MemoryFileSystem
from fsspec.registry import _registry
from pyarrow import parquet

from dlt_filesystem.error import (
    MissingConnectorOption,
    UnknownConnectorOption,
    UnusedConnectorCredential,
)
from dlt_filesystem.target.remote import (
    AzureDestination,
    BlobFS,
    BlobFSClient,
    GCSDestination,
    S3Destination,
    blob_destination_options,
)
from dlt_filesystem.util.auth import query_option_names

ROWS = [{"id": 1, "name": "Ada"}, {"id": 2, "name": "Bob"}, {"id": 3, "name": "Cy"}]

S3_AUTH = "access_key_id=KEY&secret_access_key=SECRET"
AZURE_AUTH = "account_name=acct&account_key=a2V5"
SERVICE_ACCOUNT = {
    "type": "service_account",
    "project_id": "proj",
    "private_key": "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\n",
    "client_email": "loader@proj.iam.gserviceaccount.com",
}
GCS_AUTH = "credentials_base64=" + quote(
    base64.b64encode(json.dumps(SERVICE_ACCOUNT).encode()).decode(), safe=""
)


def pipeline(destination, pipelines_dir: Path):
    return dlt.pipeline(
        pipeline_name="remote_destination",
        destination=destination,
        dataset_name="dataset",
        pipelines_dir=str(pipelines_dir),
    )


def load(destination, tmp_path: Path, table: str) -> None:
    """Run ``ROWS`` into ``table`` through a real dlt pipeline."""
    pipeline(destination, tmp_path / "pipelines").run(
        ROWS, table_name=table, loader_file_format="parquet"
    )


def read_parquet(files: dict[str, bytes]) -> list[dict]:
    rows: list[dict] = []
    for name in sorted(files):
        rows.extend(parquet.read_table(io.BytesIO(files[name])).to_pylist())
    return sorted(rows, key=lambda row: (row["id"], row["_dlt_load_id"]))


def user_columns(rows: list[dict]) -> list[dict]:
    return [{"id": row["id"], "name": row["name"]} for row in rows]


@pytest.fixture
def capturing_backend(monkeypatch):
    """Serve one protocol from a fresh in-memory filesystem and record its kwargs.

    Each call builds its own class, with its own store, so no file and no cached
    instance leaks between tests. dlt resolves the backend through fsspec's
    registry, which the monkeypatch restores afterwards.
    """

    def install(protocol: str) -> tuple[type[MemoryFileSystem], list[dict]]:
        captured: list[dict] = []

        class CapturingFileSystem(MemoryFileSystem):
            store: dict = {}
            pseudo_dirs = [""]

            def __init__(self, *args, **kwargs):
                captured.append(kwargs)
                super().__init__()

        CapturingFileSystem.protocol = protocol
        monkeypatch.setitem(_registry, protocol, CapturingFileSystem)
        return CapturingFileSystem, captured

    return install


def write_through(capturing_backend, tmp_path, destination, protocol, query, table):
    """Load ``ROWS`` through ``destination.dlt_dest`` into a capturing backend.

    Returns the parquet files the load wrote, as bytes by store key, and every
    kwargs dict the backend was constructed with.
    """
    backend, captured = capturing_backend(protocol)
    dest = destination.dlt_dest(f"{protocol}://?{query}", dest_table=table)
    load(dest, tmp_path, table.split("/")[-1])
    written = {
        key: value.getvalue()
        for key, value in backend.store.items()
        if key.endswith(".parquet")
    }
    return written, captured


# --- BlobFSClient.dataset_path ---------------------------------------------------


def test_dataset_path_override_still_overrides_dlt():
    """``BlobFSClient`` overrides dlt's internal ``FilesystemClient.dataset_path``.

    dlt reads that property wherever it lays out a dataset, so if dlt renames it or
    turns it into a method, the override goes dead without an error and tables land
    one directory deeper. This fails at the rename rather than at the layout.
    """
    upstream = inspect.getattr_static(FilesystemClient, "dataset_path")
    assert isinstance(upstream, property)
    override = inspect.getattr_static(BlobFSClient, "dataset_path")
    assert isinstance(override, property)
    assert override is not upstream


def test_blob_fs_writes_tables_at_the_bucket_root(tmp_path):
    """A table lands directly under the bucket, with no dataset directory between.

    The second load runs from a fresh local pipeline, so dlt first restores the
    first load's state from the bucket, and reads go through the overridden path
    as well as writes.
    """
    bucket = tmp_path / "bucket"

    def destination():
        return BlobFS(
            bucket_url=bucket.as_uri(),
            enable_dataset_name_normalization=False,
        )

    @dlt.resource(name="people")
    def people(marker):
        dlt.current.resource_state()["marker"] = marker
        yield ROWS

    first = pipeline(destination(), tmp_path / "first")
    first.run(people("first"), loader_file_format="parquet")

    second = pipeline(destination(), tmp_path / "second")
    second.sync_destination()
    resources = second.state["sources"]["remote_destination"]["resources"]
    assert resources["people"]["marker"] == "first"
    second.run(people("second"), loader_file_format="parquet")

    assert not (bucket / "dataset").exists()
    files = {path.name: path.read_bytes() for path in bucket.glob("people/*.parquet")}
    assert user_columns(read_parquet(files)) == user_columns(
        sorted(ROWS + ROWS, key=lambda row: row["id"])
    )
    assert (bucket / "_dlt_loads").is_dir()


# --- dlt_dest: table path and options --------------------------------------------


@pytest.mark.parametrize(
    ("uri", "table", "bucket_url"),
    [
        # no host: the first table segment is the bucket
        (f"s3://?{S3_AUTH}", "bucket/table", "s3://bucket"),
        (f"s3://?{S3_AUTH}", "bucket/a/b/table", "s3://bucket/a/b"),
        (f"s3://?{S3_AUTH}", "/bucket/table", "s3://bucket"),
        # a host names the bucket, and a URI path prefixes the table
        (f"s3://bucket?{S3_AUTH}", "table", "s3://bucket"),
        (f"s3://bucket/pre/fix?{S3_AUTH}", "a/table", "s3://bucket/pre/fix/a"),
        (f"gs://?{GCS_AUTH}", "bucket/a/table", "gs://bucket/a"),
        (f"az://?{AZURE_AUTH}", "container/a/table", "az://container/a"),
    ],
)
def test_dlt_dest_bucket_url(uri, table, bucket_url):
    destination = {"s3": S3Destination, "gs": GCSDestination, "az": AzureDestination}[
        uri.split(":", 1)[0]
    ]()
    dest = destination.dlt_dest(uri, dest_table=table)
    assert isinstance(dest, BlobFS)
    assert dest.config_params["bucket_url"] == bucket_url
    assert dest.config_params["enable_dataset_name_normalization"] is False
    assert destination.dlt_run_params(uri, table) == {"table_name": "table"}


@pytest.mark.parametrize("table", ["table", "/table/"])
def test_dlt_dest_without_a_host_needs_a_bucket_in_the_table(table):
    with pytest.raises(ValueError, match="format {bucket-name}/{path}"):
        S3Destination().dlt_dest(f"s3://?{S3_AUTH}", dest_table=table)


@pytest.mark.parametrize(
    ("uri", "table"),
    [
        (f"s3://?{S3_AUTH}", "bucket/table/"),
        (f"s3://bucket?{S3_AUTH}", "table/"),
        (f"s3://bucket?{S3_AUTH}", "/table"),
    ],
    ids=["no-host", "host", "host-leading"],
)
def test_a_slash_around_the_table_is_ignored(uri, table):
    dest = S3Destination().dlt_dest(uri, dest_table=table)
    assert dest.config_params["bucket_url"] == "s3://bucket"
    assert S3Destination().dlt_run_params(uri, table) == {"table_name": "table"}


def test_dlt_dest_passes_layout_through():
    layout = "{table_name}/{YYYY}/{load_id}.{file_id}.{ext}"
    dest = S3Destination().dlt_dest(
        f"s3://?{S3_AUTH}&layout={quote(layout)}", dest_table="bucket/table"
    )
    assert dest.config_params["layout"] == layout
    assert "kwargs" not in dest.config_params


# --- S3 ----------------------------------------------------------------------------


def test_s3_credentials():
    credentials = S3Destination().credentials(
        parse_qs(f"{S3_AUTH}&endpoint_url=http://localhost:9000")
    )
    assert isinstance(credentials, AwsCredentials)
    assert credentials.aws_access_key_id == "KEY"
    assert credentials.aws_secret_access_key == "SECRET"  # noqa: S105
    assert credentials.endpoint_url == "http://localhost:9000"


@pytest.mark.parametrize(
    ("query", "missing"),
    [
        ("secret_access_key=SECRET", "access_key_id"),
        ("access_key_id=KEY", "secret_access_key"),
    ],
)
def test_s3_missing_key_names_the_option(query, missing):
    with pytest.raises(MissingConnectorOption, match=f"^{missing} is required"):
        S3Destination().dlt_dest(f"s3://?{query}", dest_table="bucket/table")


@pytest.mark.parametrize("endpoint_url", ["localhost:9000", "http://", "/path"])
def test_s3_rejects_an_endpoint_without_scheme_and_host(endpoint_url):
    with pytest.raises(ValueError, match="Invalid endpoint_url"):
        S3Destination().dlt_dest(
            f"s3://?{S3_AUTH}&endpoint_url={endpoint_url}", dest_table="bucket/table"
        )


def test_s3_write_through(capturing_backend, tmp_path):
    written, captured = write_through(
        capturing_backend,
        tmp_path,
        S3Destination(),
        "s3",
        f"{S3_AUTH}&endpoint_url=http://localhost:9000",
        "bucket/out/people",
    )
    assert list(written) and all(
        key.startswith("s3://bucket/out/people/") for key in written
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert {
        (kwargs.get("key"), kwargs.get("secret"), kwargs.get("endpoint_url"))
        for kwargs in captured
    } == {("KEY", "SECRET", "http://localhost:9000")}


def test_s3_credentials_map_the_region():
    credentials = S3Destination().credentials(parse_qs(f"{S3_AUTH}&region=eu-west-1"))
    assert isinstance(credentials, AwsCredentials)
    assert credentials.region_name == "eu-west-1"
    assert credentials.aws_access_key_id == "KEY"


@pytest.mark.parametrize(
    ("query", "endpoint_url", "region"),
    [
        ("endpoint_url=http://localhost:9000", "http://localhost:9000", None),
        ("region=eu-west-1", None, "eu-west-1"),
        (
            "endpoint_url=http://localhost:9000&region=eu-west-1&layout=x",
            "http://localhost:9000",
            "eu-west-1",
        ),
    ],
)
def test_dlt_dest_leaves_the_keys_to_the_default_chain_when_none_is_named(
    query, endpoint_url, region
):
    dest = S3Destination().dlt_dest(f"s3://?{query}", dest_table="bucket/table")
    credentials = dest.config_params["credentials"]
    assert isinstance(credentials, AwsCredentials)
    assert credentials.aws_access_key_id is None
    assert credentials.aws_secret_access_key is None
    assert credentials.endpoint_url == endpoint_url
    assert credentials.region_name == region


def test_s3_write_through_leaves_the_keys_to_the_backend(
    capturing_backend, tmp_path, monkeypatch
):
    """A URI naming no key reaches the backend with its endpoint and region only.

    No key, secret or token is passed, exactly as for a bare ``s3://``, so s3fs
    resolves credentials through botocore's default chain when it connects: the
    execution-role case, where temporary credentials and their session token
    arrive through the environment. The environment is set here to show that the
    installed dlt does not copy it into the constructor arguments either.
    """
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ENVKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ENVSECRET")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "ENVTOKEN")
    written, captured = write_through(
        capturing_backend,
        tmp_path,
        S3Destination(),
        "s3",
        "endpoint_url=http://localhost:9000&region=eu-west-1",
        "bucket/out/people",
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert {
        (
            kwargs.get("key"),
            kwargs.get("secret"),
            kwargs.get("token"),
            kwargs.get("endpoint_url"),
            kwargs.get("client_kwargs", {}).get("region_name"),
        )
        for kwargs in captured
    } == {(None, None, None, "http://localhost:9000", "eu-west-1")}


@pytest.mark.parametrize(
    "query",
    [
        "",
        "endpoint_url=http://localhost:9000&region=eu-west-1",
    ],
)
def test_s3_write_through_fills_keys_from_dlt_config_like_a_bare_uri(
    capturing_backend, tmp_path, monkeypatch, query
):
    """Keys configured for the destination fill a keyless URI, as for a bare one.

    The URI's own endpoint and region win over configured values.
    """
    prefix = "DESTINATION__BLOBFS__CREDENTIALS__"
    monkeypatch.setenv(prefix + "AWS_ACCESS_KEY_ID", "CFGKEY")
    monkeypatch.setenv(prefix + "AWS_SECRET_ACCESS_KEY", "CFGSECRET")
    monkeypatch.setenv(prefix + "AWS_SESSION_TOKEN", "CFGTOKEN")
    monkeypatch.setenv(prefix + "ENDPOINT_URL", "http://configured:1")
    monkeypatch.setenv(prefix + "REGION_NAME", "ap-southeast-2")
    written, captured = write_through(
        capturing_backend, tmp_path, S3Destination(), "s3", query, "bucket/out/people"
    )
    assert user_columns(read_parquet(written)) == ROWS
    endpoint_url, region = (
        ("http://localhost:9000", "eu-west-1")
        if query
        else ("http://configured:1", "ap-southeast-2")
    )
    assert {
        (
            kwargs.get("key"),
            kwargs.get("secret"),
            kwargs.get("token"),
            kwargs.get("endpoint_url"),
            kwargs.get("client_kwargs", {}).get("region_name"),
        )
        for kwargs in captured
    } == {("CFGKEY", "CFGSECRET", "CFGTOKEN", endpoint_url, region)}


def test_s3_keyed_uri_leaves_unset_fields_to_dlt_config(
    capturing_backend, tmp_path, monkeypatch
):
    """Both keys in the URI still leave a session token and region to dlt config.

    The URI's endpoint wins over the configured one.
    """
    prefix = "DESTINATION__BLOBFS__CREDENTIALS__"
    monkeypatch.setenv(prefix + "AWS_SESSION_TOKEN", "CFGTOKEN")
    monkeypatch.setenv(prefix + "REGION_NAME", "ap-southeast-2")
    monkeypatch.setenv(prefix + "ENDPOINT_URL", "http://configured:1")
    written, captured = write_through(
        capturing_backend,
        tmp_path,
        S3Destination(),
        "s3",
        "access_key_id=K&secret_access_key=S&endpoint_url=http://localhost:9000",
        "bucket/out/people",
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert {
        (
            kwargs.get("key"),
            kwargs.get("secret"),
            kwargs.get("token"),
            kwargs.get("endpoint_url"),
            kwargs.get("client_kwargs", {}).get("region_name"),
        )
        for kwargs in captured
    } == {("K", "S", "CFGTOKEN", "http://localhost:9000", "ap-southeast-2")}


@pytest.mark.parametrize(
    ("query", "missing"),
    [
        ("access_key_id=&endpoint_url=http://localhost:9000", "access_key_id"),
        ("secret_access_key=&region=eu-west-1", "access_key_id"),
        ("access_key_id=KEY&endpoint_url=http://localhost:9000", "secret_access_key"),
        ("secret_access_key=SECRET&region=eu-west-1", "access_key_id"),
        ("endpoint_url=", "endpoint_url"),
        ("region=&layout=x", "region"),
        ("aws_access_key_id=KEY&aws_secret_access_key=SECRET", "access_key_id"),
    ],
)
def test_dlt_dest_refuses_a_named_key_beside_an_endpoint_or_region(query, missing):
    with pytest.raises(MissingConnectorOption, match=f"^{missing} is required"):
        S3Destination().dlt_dest(f"s3://?{query}", dest_table="bucket/table")


@pytest.mark.parametrize(
    ("query", "unknown"),
    [
        ("endpont_url=http://localhost:4566", "endpont_url"),
        ("account_name=x", "account_name"),
        ("regoin=eu-west-1&layout=x", "regoin"),
        ("endpoint_url=http://localhost:9000&endpoint=http://x:1", "endpoint"),
    ],
)
def test_dlt_dest_refuses_an_unknown_option_without_keys(query, unknown):
    """layout is the destination's own option, so it is never the one named."""
    with pytest.raises(UnknownConnectorOption, match=rf"option\(s\) {unknown}\. "):
        S3Destination().dlt_dest(f"s3://?{query}", dest_table="bucket/table")


@pytest.mark.parametrize(
    ("query", "unknown"),
    [
        ("endpont_url=http://x:1", "endpont_url"),
        ("session_token=TOKEN", "session_token"),
        ("aws_session_token=TOKEN", "aws_session_token"),
        ("aws_access_key_id=KEY2", "aws_access_key_id"),
        ("foo=bar", "foo"),
        ("regoin=eu-west-1&layout=x", "regoin"),
        ("account_name=x&endpoint=http://x:1", "account_name, endpoint"),
    ],
)
def test_dlt_dest_refuses_an_unknown_option_beside_both_keys(query, unknown):
    """With keys the URI reads only them, the endpoint and the region, so anything
    else would be dropped and the load sent to AWS with keys meant elsewhere."""
    with pytest.raises(
        UnknownConnectorOption,
        match=rf"^S3 does not recognise the URI option\(s\) {unknown}\. "
        "With keys it reads only access_key_id, secret_access_key, endpoint_url "
        r"and region, and takes no session token\.$",
    ):
        S3Destination().dlt_dest(f"s3://?{S3_AUTH}&{query}", dest_table="bucket/table")


@pytest.mark.parametrize(
    ("query", "missing"),
    [("endpoint_url=", "endpoint_url"), ("region=&layout=x", "region")],
)
def test_dlt_dest_refuses_a_blank_endpoint_or_region_beside_both_keys(query, missing):
    """A blank endpoint would otherwise send the keys to AWS itself."""
    with pytest.raises(MissingConnectorOption, match=f"^{missing} is required"):
        S3Destination().dlt_dest(f"s3://?{S3_AUTH}&{query}", dest_table="bucket/table")


def test_s3_write_through_with_keys_carries_endpoint_region_and_layout(
    capturing_backend, tmp_path
):
    layout = "{table_name}/{load_id}.{file_id}.{ext}"
    written, captured = write_through(
        capturing_backend,
        tmp_path,
        S3Destination(),
        "s3",
        f"{S3_AUTH}&endpoint_url=http://localhost:9000&region=eu-west-1"
        f"&layout={quote(layout)}",
        "bucket/out/people",
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert {
        (
            kwargs.get("key"),
            kwargs.get("secret"),
            kwargs.get("endpoint_url"),
            kwargs.get("client_kwargs", {}).get("region_name"),
        )
        for kwargs in captured
    } == {("KEY", "SECRET", "http://localhost:9000", "eu-west-1")}


@pytest.mark.parametrize(
    "query",
    [
        "filesystem_incremental=true",
        "column_types=" + quote('{"id": "bigint"}'),
        "reader_hints=" + quote('{"header": 0}'),
    ],
)
def test_dlt_dest_with_keys_still_ignores_this_packages_run_options(query):
    """These names are this package's own, documented as arriving on the query too,
    so beside keys they are not refused as options S3 does not recognise."""
    dest = S3Destination().dlt_dest(f"s3://?{S3_AUTH}&{query}", dest_table="bucket/t")
    credentials = dest.config_params["credentials"]
    assert (credentials.aws_access_key_id, credentials.endpoint_url) == ("KEY", None)
    assert "kwargs" not in dest.config_params


def test_blob_destination_options_with_keys_ignores_other_options_without_names():
    """A caller holding only parsed params keeps the old rule: keys, nothing else."""
    options = blob_destination_options("s3", parse_qs(f"{S3_AUTH}&session_token=T"))
    credentials = options["credentials"]
    assert (credentials.aws_access_key_id, credentials.aws_session_token) == (
        "KEY",
        None,
    )


def test_blob_destination_options_leaves_layout_out_of_the_option_check():
    """A caller passing the raw query's names, layout included, is not refused."""
    query = "endpoint_url=http://localhost:9000&layout=x"
    params = parse_qs(query)
    params.pop("layout")
    options = blob_destination_options(
        "s3", params, named=True, named_options=query_option_names(query)
    )
    assert options["credentials"].endpoint_url == "http://localhost:9000"


def test_blob_destination_options_stays_strict_without_named_options():
    """A caller holding only parsed params keeps the old rule for S3."""
    with pytest.raises(MissingConnectorOption, match="^access_key_id"):
        blob_destination_options("s3", parse_qs("endpoint_url=http://localhost:9000"))


@pytest.mark.parametrize(
    ("query", "refused"),
    [
        ("endpoint_url=http://localhost:9000", False),
        ("access_key_id=&endpoint_url=http://localhost:9000", True),
        ("access_key_id=", True),
    ],
)
def test_blob_destination_options_follows_dlt_dest_with_the_raw_query(query, refused):
    named_options = query_option_names(query)
    call = partial(
        blob_destination_options,
        "s3",
        parse_qs(query),
        named=any(key != "layout" for key in named_options),
        named_options=named_options,
    )
    if refused:
        with pytest.raises(MissingConnectorOption):
            call()
    else:
        assert call()["credentials"].aws_access_key_id is None


# --- GCS ---------------------------------------------------------------------------


def test_gcs_credentials_from_base64():
    credentials = GCSDestination().credentials(parse_qs(GCS_AUTH))
    assert credentials == SERVICE_ACCOUNT


def test_gcs_credentials_from_path(tmp_path):
    path = tmp_path / "service-account.json"
    path.write_text(json.dumps(SERVICE_ACCOUNT))
    credentials = GCSDestination().credentials({"credentials_path": [str(path)]})
    assert credentials == SERVICE_ACCOUNT


def test_gcs_missing_credentials():
    with pytest.raises(
        MissingConnectorOption, match="credentials_path or credentials_base64"
    ):
        GCSDestination().dlt_dest("gs://?project=proj", dest_table="bucket/table")


def test_gcs_write_through(capturing_backend, tmp_path):
    written, captured = write_through(
        capturing_backend, tmp_path, GCSDestination(), "gs", GCS_AUTH, "bucket/people"
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert captured
    assert all(kwargs["project"] == "proj" for kwargs in captured)
    for kwargs in captured:
        token = kwargs["token"]
        assert {name: token.get(name) for name in SERVICE_ACCOUNT} == SERVICE_ACCOUNT


# --- GCS: a URI credential is used or refused --------------------------------------
#
# dlt replaces a GCS credential it cannot complete from config with Google's
# Application Default Credentials (ADC). These tests fake ADC by patching the one
# lookup dlt makes, so they never reach a real credential on the machine.

OAUTH_USER = {
    "type": "authorized_user",
    "client_id": "client.apps.googleusercontent.com",
    "client_secret": "client-secret",
    "refresh_token": "refresh-token",
    "project_id": "proj",
}
PARTIAL_SERVICE_ACCOUNT = {
    key: value for key, value in SERVICE_ACCOUNT.items() if key != "private_key"
}
UNTYPED_SERVICE_ACCOUNT = {k: v for k, v in SERVICE_ACCOUNT.items() if k != "type"}
CONFIG_PRIVATE_KEY = "-----BEGIN PRIVATE KEY-----\nconfig\n-----END PRIVATE KEY-----\n"


def gcs_query(credential) -> str:
    encoded = base64.b64encode(json.dumps(credential).encode()).decode()
    return "credentials_base64=" + quote(encoded, safe="")


class _DefaultGoogleCredentials:
    quota_project_id = "adc-project"


@pytest.fixture
def adc(monkeypatch):
    """Make ADC visible (the default) or hidden, and keep dlt config out of it."""
    for name in list(os.environ):
        if name.startswith(("DESTINATION__", "GOOGLE_")):
            monkeypatch.delenv(name)

    def set_visible(visible: bool) -> None:
        found = (
            (_DefaultGoogleCredentials(), "adc-project") if visible else (None, None)
        )
        monkeypatch.setattr(
            GcpDefaultCredentials,
            "_get_default_credentials",
            staticmethod(lambda retry_timeout_s=600.0: found),
        )

    set_visible(True)
    return set_visible


def resolve_gcs(uri: str, tmp_path: Path):
    """Resolve a ``dlt_dest`` destination's credentials the way a load does."""
    dest = GCSDestination().dlt_dest(uri, dest_table="bucket/table")
    initial = dest.spec()
    initial.dataset_name = "dataset"
    initial.local_dir = str(tmp_path)
    return dest.configuration(initial).credentials


@pytest.mark.parametrize(
    ("credential", "missing"),
    [
        (PARTIAL_SERVICE_ACCOUNT, "private_key"),
        ({}, "client_email, private_key"),
        (None, "client_email, private_key"),
        # an explicit null is not completed from config, so it is refused as
        # missing; before this check it loaded with ADC
        ({**SERVICE_ACCOUNT, "private_key": None}, "private_key"),
    ],
    ids=["partial", "empty-object", "null", "null-private-key"],
)
def test_gcs_incomplete_uri_credential_is_refused_when_adc_is_visible(
    adc, tmp_path, credential, missing
):
    with pytest.raises(UnusedConnectorCredential, match=f"still lacks {missing} "):
        resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)


def test_gcs_refusal_is_a_missing_connector_option(adc, tmp_path):
    with pytest.raises(MissingConnectorOption, match="destination.BlobFS.credentials"):
        resolve_gcs(f"gs://bucket?{gcs_query(PARTIAL_SERVICE_ACCOUNT)}", tmp_path)


def test_gcs_incomplete_uri_credential_still_fails_without_adc(adc, tmp_path):
    adc(False)
    with pytest.raises(ConfigFieldMissingException, match="credentials"):
        resolve_gcs(f"gs://bucket?{gcs_query(PARTIAL_SERVICE_ACCOUNT)}", tmp_path)


def test_gcs_uri_credential_completed_from_config_is_used(adc, tmp_path, monkeypatch):
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__PRIVATE_KEY", CONFIG_PRIVATE_KEY
    )
    credentials = resolve_gcs(
        f"gs://bucket?{gcs_query(PARTIAL_SERVICE_ACCOUNT)}", tmp_path
    )
    assert isinstance(credentials, GcpServiceAccountCredentials)
    assert not credentials.has_default_credentials()
    token = credentials.to_gcs_credentials()["token"]
    assert token["client_email"] == SERVICE_ACCOUNT["client_email"]
    assert token["private_key"] == CONFIG_PRIVATE_KEY


@pytest.mark.parametrize("visible", [True, False], ids=["adc", "no-adc"])
@pytest.mark.parametrize("source", ["base64", "path"])
def test_gcs_complete_uri_credential_is_used(adc, tmp_path, visible, source):
    adc(visible)
    if source == "path":
        path = tmp_path / "service-account.json"
        path.write_text(json.dumps(SERVICE_ACCOUNT))
        query = "credentials_path=" + quote(str(path), safe="")
    else:
        query = gcs_query(SERVICE_ACCOUNT)
    credentials = resolve_gcs(f"gs://bucket?{query}", tmp_path)
    assert not credentials.has_default_credentials()
    gcs = credentials.to_gcs_credentials()
    assert gcs["project"] == "proj"
    assert {name: gcs["token"].get(name) for name in SERVICE_ACCOUNT} == SERVICE_ACCOUNT


def test_gcs_blank_private_key_is_passed_on_as_before(adc, tmp_path):
    """dlt counts a blank value as set, so this never reaches ADC and is not refused."""
    credential = {**SERVICE_ACCOUNT, "private_key": ""}
    credentials = resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)
    assert not credentials.has_default_credentials()
    assert credentials.to_gcs_credentials()["token"]["private_key"] == ""


def test_gcs_oauth_uri_credential_is_used_without_adc(adc, tmp_path):
    adc(False)
    credentials = resolve_gcs(f"gs://bucket?{gcs_query(OAUTH_USER)}", tmp_path)
    assert isinstance(credentials, GcpOAuthCredentials)
    assert not credentials.has_default_credentials()
    token = credentials.to_gcs_credentials()["token"]
    assert token["refresh_token"] == OAUTH_USER["refresh_token"]


def test_gcs_oauth_uri_credential_is_refused_when_adc_is_visible(adc, tmp_path):
    with pytest.raises(UnusedConnectorCredential) as raised:
        resolve_gcs(f"gs://bucket?{gcs_query(OAUTH_USER)}", tmp_path)
    message = str(raised.value)
    assert "authorized_user (OAuth) credential as a service account" in message
    assert "lacks" not in message


@pytest.mark.parametrize("visible", [True, False], ids=["adc", "no-adc"])
@pytest.mark.parametrize(
    "credential",
    [OAUTH_USER, {k: v for k, v in OAUTH_USER.items() if k != "type"}],
    ids=["typed", "untyped"],
)
def test_gcs_oauth_uri_credential_is_refused_when_config_holds_a_service_account(
    adc, tmp_path, monkeypatch, visible, credential
):
    """dlt tries a service account first, so config fields would replace the OAuth JSON."""
    adc(visible)
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__CLIENT_EMAIL",
        SERVICE_ACCOUNT["client_email"],
    )
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__PRIVATE_KEY", CONFIG_PRIVATE_KEY
    )
    with pytest.raises(UnusedConnectorCredential, match="service-account fields"):
        resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)


def set_config_oauth(monkeypatch) -> None:
    for field, value in [
        ("CLIENT_ID", "config.apps.googleusercontent.com"),
        ("CLIENT_SECRET", "config-secret"),
        ("REFRESH_TOKEN", "config-refresh-token"),
        ("PROJECT_ID", "config-project"),
    ]:
        monkeypatch.setenv(f"DESTINATION__BLOBFS__CREDENTIALS__{field}", value)


@pytest.mark.parametrize(
    "credential",
    [
        PARTIAL_SERVICE_ACCOUNT,
        {k: v for k, v in PARTIAL_SERVICE_ACCOUNT.items() if k != "type"},
        {"project_id": "proj", "private_key_id": "key"},
        {"private_key": None},
        None,
    ],
    ids=["typed", "untyped", "key-id-only", "null-private-key", "null"],
)
def test_gcs_incomplete_uri_credential_is_refused_when_config_holds_oauth(
    adc, tmp_path, monkeypatch, credential
):
    """dlt falls through to OAuth, so config fields would replace the service account."""
    adc(False)
    set_config_oauth(monkeypatch)
    with pytest.raises(UnusedConnectorCredential) as raised:
        resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)
    message = str(raised.value)
    assert "resolved OAuth fields from its configuration" in message
    assert "authorized_user" not in message


def test_gcs_oauth_uri_credential_wins_over_config_oauth(adc, tmp_path, monkeypatch):
    adc(False)
    set_config_oauth(monkeypatch)
    untyped = {k: v for k, v in OAUTH_USER.items() if k != "type"}
    for credential in (OAUTH_USER, untyped):
        credentials = resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)
        assert isinstance(credentials, GcpOAuthCredentials)
        token = credentials.to_gcs_credentials()["token"]
        assert token["refresh_token"] == OAUTH_USER["refresh_token"]


def test_gcs_untyped_oauth_uri_credential_is_used_or_refused_as_oauth(adc, tmp_path):
    untyped = (
        f"gs://bucket?{gcs_query({k: v for k, v in OAUTH_USER.items() if k != 'type'})}"
    )
    with pytest.raises(UnusedConnectorCredential, match="authorized_user"):
        resolve_gcs(untyped, tmp_path)
    adc(False)
    credentials = resolve_gcs(untyped, tmp_path)
    assert isinstance(credentials, GcpOAuthCredentials)
    token = credentials.to_gcs_credentials()["token"]
    assert token["refresh_token"] == OAUTH_USER["refresh_token"]


@pytest.mark.parametrize(
    ("credential", "config_private_key"),
    [
        ({**UNTYPED_SERVICE_ACCOUNT, "refresh_token": "refresh-token"}, False),
        ({**UNTYPED_SERVICE_ACCOUNT, "refresh_token": None}, False),
        (
            {
                k: v
                for k, v in {**UNTYPED_SERVICE_ACCOUNT, "refresh_token": "t"}.items()
                if k != "private_key"
            },
            True,
        ),
    ],
    ids=["complete", "null-refresh-token", "config-completed"],
)
def test_gcs_untyped_service_account_with_a_refresh_token_is_used(
    adc, tmp_path, monkeypatch, credential, config_private_key
):
    """Service-account fields beside a refresh token resolve as the service account."""
    adc(False)
    if config_private_key:
        monkeypatch.setenv(
            "DESTINATION__BLOBFS__CREDENTIALS__PRIVATE_KEY", CONFIG_PRIVATE_KEY
        )
    credentials = resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)
    assert not isinstance(credentials, GcpOAuthCredentials)
    assert not credentials.has_default_credentials()
    token = credentials.to_gcs_credentials()["token"]
    assert token["client_email"] == SERVICE_ACCOUNT["client_email"]


def test_gcs_oauth_fields_under_another_type_are_used(adc, tmp_path):
    adc(False)
    credential = {**OAUTH_USER, "type": "external_account"}
    credentials = resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)
    assert isinstance(credentials, GcpOAuthCredentials)
    token = credentials.to_gcs_credentials()["token"]
    assert token["refresh_token"] == OAUTH_USER["refresh_token"]


@pytest.mark.parametrize(
    "config", ["oauth", "service-account", "none", "adc"], ids=lambda c: c
)
def test_gcs_access_token_only_uri_credential_is_refused(
    adc, tmp_path, monkeypatch, config
):
    """gcsfs drops an access token, so whatever else dlt resolves would name the user."""
    adc(config == "adc")
    if config == "oauth":
        set_config_oauth(monkeypatch)
    if config == "service-account":
        monkeypatch.setenv(
            "DESTINATION__BLOBFS__CREDENTIALS__CLIENT_EMAIL",
            SERVICE_ACCOUNT["client_email"],
        )
        monkeypatch.setenv(
            "DESTINATION__BLOBFS__CREDENTIALS__PRIVATE_KEY", CONFIG_PRIVATE_KEY
        )
    credential = {"token": "access-token", "project_id": "proj"}
    with pytest.raises(UnusedConnectorCredential, match="access token and no refresh"):
        resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)


def test_gcs_uri_refresh_token_replaced_by_a_config_access_token_is_refused(
    adc, tmp_path, monkeypatch
):
    """dlt can prefer a configured access token over the URI's refresh token."""
    adc(False)
    monkeypatch.setenv("DESTINATION__BLOBFS__CREDENTIALS__TOKEN", "config-access-token")
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__CLIENT_SECRET", "config-secret"
    )
    credential = {
        "project_id": "proj",
        "private_key_id": "key",
        "refresh_token": "refresh-token",
    }
    with pytest.raises(
        UnusedConnectorCredential, match="resolved OAuth fields from its configuration"
    ):
        resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)


def set_config_service_account(monkeypatch) -> None:
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__CLIENT_EMAIL", "config@proj.iam.example"
    )
    monkeypatch.setenv("DESTINATION__BLOBFS__CREDENTIALS__PROJECT_ID", "config-project")
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__PRIVATE_KEY", CONFIG_PRIVATE_KEY
    )


@pytest.mark.parametrize(
    ("credential", "config"),
    [
        ({"type": "authorized_user", "token": "t", "project_id": "p"}, "oauth"),
        ({"type": "service_account", "token": "t", "project_id": "p"}, "sa"),
        ({"token": "t", "private_key_id": "k", "project_id": "p"}, "sa"),
        ({"refresh_token": "r", "private_key_id": "k", "project_id": "p"}, "sa"),
        ({k: v for k, v in OAUTH_USER.items() if k != "refresh_token"}, "oauth"),
        ({}, "sa"),
        (None, "sa"),
    ],
    ids=[
        "typed-oauth-access-token",
        "typed-sa-access-token",
        "access-token-key-id",
        "refresh-token-key-id",
        "oauth-without-refresh-token",
        "empty-object",
        "null",
    ],
)
def test_gcs_identity_supplied_only_by_config_is_refused(
    adc, tmp_path, monkeypatch, credential, config
):
    """Config may complete a URI credential, never supply its whole identity."""
    adc(False)
    if config == "oauth":
        set_config_oauth(monkeypatch)
    else:
        set_config_service_account(monkeypatch)
    with pytest.raises(UnusedConnectorCredential):
        resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)


def test_gcs_oauth_uri_credential_is_completed_from_config(adc, tmp_path, monkeypatch):
    adc(False)
    monkeypatch.setenv("DESTINATION__BLOBFS__CREDENTIALS__CLIENT_ID", "config-client")
    credential = {k: v for k, v in OAUTH_USER.items() if k != "client_id"}
    credentials = resolve_gcs(f"gs://bucket?{gcs_query(credential)}", tmp_path)
    assert isinstance(credentials, GcpOAuthCredentials)
    assert credentials.client_id == "config-client"
    token = credentials.to_gcs_credentials()["token"]
    assert token["refresh_token"] == OAUTH_USER["refresh_token"]


def test_gcs_complete_uri_credential_wins_over_config(adc, tmp_path, monkeypatch):
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__CLIENT_EMAIL", "other@proj.iam.example"
    )
    credentials = resolve_gcs(f"gs://bucket?{gcs_query(SERVICE_ACCOUNT)}", tmp_path)
    assert not credentials.has_default_credentials()
    token = credentials.to_gcs_credentials()["token"]
    assert token["client_email"] == SERVICE_ACCOUNT["client_email"]


@pytest.mark.parametrize("uri", ["gs://bucket", "gs://bucket?layout=x"])
def test_gcs_without_a_uri_credential_keeps_the_default_chain(adc, tmp_path, uri):
    credentials = resolve_gcs(uri, tmp_path)
    assert credentials.has_default_credentials()
    assert credentials.to_gcs_credentials()["token"] is None


def test_gcs_credential_from_config_only_keeps_the_default_chain(
    adc, tmp_path, monkeypatch
):
    """Only a credential the URI names is checked; config alone keeps dlt's fallback."""
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__CLIENT_EMAIL",
        SERVICE_ACCOUNT["client_email"],
    )
    credentials = resolve_gcs("gs://bucket", tmp_path)
    assert credentials.has_default_credentials()


def test_gcs_uri_credential_mark_reaches_the_pipeline(adc, tmp_path):
    dest = GCSDestination().dlt_dest(
        f"gs://?{gcs_query(OAUTH_USER)}", dest_table="bucket/people"
    )
    assert dest._gcs_uri_credential_type == "authorized_user"
    assert Destination.from_reference(dest) is dest
    assert pipeline(dest, tmp_path / "pipelines").destination is dest


@pytest.mark.parametrize(
    ("query", "mark"),
    [
        (GCS_AUTH, "service_account"),
        (gcs_query(None), ""),
        (gcs_query({"type": 1}), ""),
        ("layout=x", None),
        ("", None),
    ],
)
def test_gcs_uri_credential_mark_follows_the_query(query, mark):
    dest = GCSDestination().dlt_dest(f"gs://?{query}", dest_table="bucket/people")
    assert dest._gcs_uri_credential_type == mark


def test_gcs_refusal_stops_a_load_before_the_backend_is_built(
    adc, capturing_backend, tmp_path
):
    backend, captured = capturing_backend("gs")
    dest = GCSDestination().dlt_dest(
        f"gs://?{gcs_query(PARTIAL_SERVICE_ACCOUNT)}", dest_table="bucket/people"
    )
    with pytest.raises(Exception) as raised:
        load(dest, tmp_path, "people")
    cause = raised.value
    while not isinstance(cause, UnusedConnectorCredential) and cause.__context__:
        cause = cause.__context__
    assert isinstance(cause, UnusedConnectorCredential)
    assert captured == []
    assert backend.store == {}


def test_gcs_refusal_stops_dataset_access_before_the_backend_is_built(
    adc, capturing_backend, tmp_path
):
    _, captured = capturing_backend("gs")
    dest = GCSDestination().dlt_dest(
        f"gs://?{gcs_query(PARTIAL_SERVICE_ACCOUNT)}", dest_table="bucket/people"
    )
    dataset = dlt.dataset(dest, "dataset")
    with pytest.raises(UnusedConnectorCredential):
        dataset.row_counts().fetchall()
    assert captured == []


def test_gcs_destination_rebuilt_from_pipeline_state_carries_no_uri_credential(
    adc, capturing_backend, tmp_path
):
    """dlt rebuilds an attached pipeline's destination from its type and name only.

    The rebuilt ``BlobFS`` has neither the mark nor the URI's credential, so its
    credentials come from config or the default chain, as for a bare bucket URL.
    """
    capturing_backend("gs")
    dest = GCSDestination().dlt_dest(f"gs://?{GCS_AUTH}", dest_table="bucket/people")
    load(dest, tmp_path, "people")
    attached = dlt.attach(
        "remote_destination", pipelines_dir=str(tmp_path / "pipelines")
    )
    rebuilt = attached.destination
    assert isinstance(rebuilt, BlobFS)
    assert rebuilt is not dest
    assert rebuilt._gcs_uri_credential_type is None
    assert "credentials" not in rebuilt.config_params


# --- Azure -------------------------------------------------------------------------


def test_azure_account_key_credentials():
    credentials = AzureDestination().credentials(
        parse_qs(f"{AZURE_AUTH}&account_host=acct.blob.core.chinacloudapi.cn")
    )
    assert type(credentials) is AzureCredentials
    assert credentials.azure_storage_account_name == "acct"
    assert credentials.azure_storage_account_key == "a2V5"
    assert credentials.azure_account_host == "acct.blob.core.chinacloudapi.cn"


def test_azure_service_principal_credentials():
    credentials = AzureDestination().credentials(
        parse_qs("account_name=acct&tenant_id=t&client_id=c&client_secret=s")
    )
    assert isinstance(credentials, AzureServicePrincipalCredentials)
    assert credentials.azure_storage_account_name == "acct"
    assert credentials.azure_tenant_id == "t"
    assert credentials.azure_client_id == "c"
    assert credentials.azure_client_secret == "s"  # noqa: S105


# Each query is URL-encoded the way a caller has to: a base64 account key carries
# ``+ / =``, and a SAS token carries its own ``& =`` pairs, which ``parse_qs`` would
# otherwise turn into a space and into stray parameters.
azure_write_cases = [
    (
        "account_name=acct&account_key=a2V5%2Bx%2F%3D%3D",
        {"account_name": "acct", "account_key": "a2V5+x/=="},
    ),
    (
        "account_name=acct&sas_token=sv%3D2021%26sig%3Da%2Fb%2Bc%3D%3D",
        {"account_name": "acct", "sas_token": "sv=2021&sig=a/b+c=="},
    ),
    (
        "account_name=acct&tenant_id=t&client_id=c&client_secret=s"
        "&account_host=acct.blob.core.chinacloudapi.cn",
        {
            "tenant_id": "t",
            "client_id": "c",
            "client_secret": "s",
            "account_host": "acct.blob.core.chinacloudapi.cn",
        },
    ),
    (
        f"{AZURE_AUTH}&account_host=acct.blob.core.chinacloudapi.cn",
        {"account_host": "acct.blob.core.chinacloudapi.cn"},
    ),
]


@pytest.mark.parametrize(
    ("query", "expected"),
    azure_write_cases,
    ids=["encoded-account-key", "encoded-sas-token", "service-principal", "host"],
)
def test_azure_write_through(capturing_backend, tmp_path, query, expected):
    written, captured = write_through(
        capturing_backend, tmp_path, AzureDestination(), "az", query, "container/out"
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert captured
    for kwargs in captured:
        assert {name: kwargs.get(name) for name in expected} == expected


def test_azure_connection_string_write_through(capturing_backend, tmp_path):
    """dlt has no connection-string credential, so the string bypasses it and
    reaches adlfs as a constructor argument. ``api_version`` stays behind, since
    adlfs drops it on that path anyway."""
    connection_string = (
        "DefaultEndpointsProtocol=http;AccountName=acct;AccountKey=a2V5;"
        "BlobEndpoint=http://127.0.0.1:10000/acct;"
    )
    query = f"connection_string={quote(connection_string, safe='')}"
    written, captured = write_through(
        capturing_backend,
        tmp_path,
        AzureDestination(),
        "az",
        f"{query}&api_version=2025-11-05",
        "container/out",
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert captured
    for kwargs in captured:
        assert kwargs["connection_string"] == connection_string
        assert "api_version" not in kwargs
        assert "account_key" not in kwargs


def test_azure_connection_string_takes_nothing_from_dlt_config(
    capturing_backend, tmp_path, monkeypatch
):
    """A connection string reaches dlt already resolved, so config fills nothing."""
    monkeypatch.setenv(
        "DESTINATION__BLOBFS__CREDENTIALS__AZURE_STORAGE_ACCOUNT_NAME", "cfgacct"
    )
    connection_string = (
        "DefaultEndpointsProtocol=http;AccountName=acct;AccountKey=a2V5;"
        "BlobEndpoint=http://127.0.0.1:10000/acct;"
    )
    _, captured = write_through(
        capturing_backend,
        tmp_path,
        AzureDestination(),
        "az",
        f"connection_string={quote(connection_string, safe='')}",
        "container/out",
    )
    assert captured
    assert all(kwargs.get("account_name") != "cfgacct" for kwargs in captured)


def test_a_bare_azure_uri_reads_dlt_config_under_blobfs(
    capturing_backend, tmp_path, monkeypatch
):
    """An empty query leaves the credentials to dlt, which reads them under this
    destination's own section, ``destination.BlobFS``, and never under the
    ``destination.filesystem`` section dlt documents for its filesystem destination."""
    prefix = "DESTINATION__{}__CREDENTIALS__AZURE_STORAGE_ACCOUNT_{}"
    monkeypatch.setenv(prefix.format("FILESYSTEM", "NAME"), "other")
    monkeypatch.setenv(prefix.format("BLOBFS", "NAME"), "acct")
    monkeypatch.setenv(prefix.format("BLOBFS", "KEY"), "a2V5")
    written, captured = write_through(
        capturing_backend, tmp_path, AzureDestination(), "az", "", "container/out"
    )
    assert user_columns(read_parquet(written)) == ROWS
    assert captured
    for kwargs in captured:
        assert (kwargs.get("account_name"), kwargs.get("account_key")) == (
            "acct",
            "a2V5",
        )


@pytest.mark.parametrize(
    ("query", "error", "match"),
    [
        ("account_name=acct", MissingConnectorOption, "is required"),
        ("account_key=a2V5", MissingConnectorOption, "^account_name is required"),
        (
            "account_name=acct&tenant_id=t&client_id=c",
            MissingConnectorOption,
            "client_secret",
        ),
        (
            f"{AZURE_AUTH}&tenant_id=t&client_id=c&client_secret=s",
            ValueError,
            "Conflicting Azure credentials",
        ),
        (
            f"{AZURE_AUTH}&sas_token=sv%3Dx",
            ValueError,
            "Conflicting Azure credentials",
        ),
        (
            "connection_string=UseDevelopmentStorage%3Dtrue&account_key=a2V5",
            ValueError,
            "cannot be combined with account_key",
        ),
    ],
    ids=[
        "no-key",
        "no-account",
        "partial-service-principal",
        "key-and-service-principal",
        "key-and-sas",
        "connection-string-and-key",
    ],
)
def test_azure_rejects_incomplete_or_conflicting_auth(query, error, match):
    with pytest.raises(error, match=match):
        AzureDestination().dlt_dest(f"az://?{query}", dest_table="container/table")


# --- blob_destination_options -------------------------------------------------------


@pytest.mark.parametrize(
    ("protocol", "query", "credentials_type"),
    [
        ("s3", S3_AUTH, AwsCredentials),
        ("gs", GCS_AUTH, dict),
        ("az", AZURE_AUTH, AzureCredentials),
    ],
)
def test_blob_destination_options_builds_credentials(protocol, query, credentials_type):
    options = blob_destination_options(protocol, parse_qs(query))
    assert set(options) == {"credentials"}
    assert isinstance(options["credentials"], credentials_type)


@pytest.mark.parametrize("protocol", ["s3", "gs", "az"])
def test_blob_destination_options_leaves_an_empty_query_to_dlt(protocol):
    assert blob_destination_options(protocol, {}) == {}


def test_blob_destination_options_ignores_protocols_dlt_does_not_type():
    assert blob_destination_options("sftp", parse_qs("username=u")) == {}


def test_blob_destination_options_forwards_a_connection_string():
    connection_string = "UseDevelopmentStorage=true"
    options = blob_destination_options("az", {"connection_string": [connection_string]})
    assert options["kwargs"] == {"connection_string": connection_string}


def test_blob_destination_options_is_strict_once_a_query_is_given():
    with pytest.raises(MissingConnectorOption, match="^secret_access_key"):
        blob_destination_options("s3", parse_qs("access_key_id=KEY"))


@pytest.mark.parametrize(
    ("destination", "protocol"),
    [(S3Destination, "s3"), (GCSDestination, "gs"), (AzureDestination, "az")],
)
def test_dlt_dest_leaves_an_empty_query_to_dlt(destination, protocol):
    dest = destination().dlt_dest(f"{protocol}://", dest_table="bucket/table")
    assert "credentials" not in dest.config_params
    assert "kwargs" not in dest.config_params


def test_dlt_dest_leaves_a_layout_only_query_to_dlt():
    dest = S3Destination().dlt_dest("s3://?layout=x", dest_table="bucket/table")
    assert dest.config_params["layout"] == "x"
    assert "credentials" not in dest.config_params


def test_dlt_dest_is_strict_once_a_credential_is_given():
    with pytest.raises(MissingConnectorOption, match="^secret_access_key"):
        S3Destination().dlt_dest("s3://?access_key_id=KEY", dest_table="bucket/table")


@pytest.mark.parametrize(
    "uri",
    [
        "s3://?access_key_id=&secret_access_key=",
        "s3://?access_key_id=&layout=x",
        "gs://?credentials_base64=",
        "az://?connection_string=",
    ],
)
def test_dlt_dest_is_strict_when_a_credential_is_blank(uri):
    destination = {"s3": S3Destination, "gs": GCSDestination, "az": AzureDestination}[
        uri.split(":", 1)[0]
    ]()
    with pytest.raises(MissingConnectorOption):
        destination.dlt_dest(uri, dest_table="bucket/table")
