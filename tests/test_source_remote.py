from dataclasses import dataclass
from unittest.mock import MagicMock, patch
from urllib.parse import quote, urlparse

import pytest

from dlt_filesystem.error import MissingConnectorOption, UnknownConnectorOption
from dlt_filesystem.source.error import UnsupportedEndpointError
from dlt_filesystem.source.format.registry import supported_file_format_message
from dlt_filesystem.source.fsspec.databricks import DatabricksSource
from dlt_filesystem.source.fsspec.ftp import FTPSource
from dlt_filesystem.source.fsspec.r2 import R2Source
from dlt_filesystem.source.impl.remote import (
    AzureSource,
    S3Source,
    SFTPSource,
    _AzureArrowFSWrapper,
    _R2ArrowFSWrapper,
    _S3CompatibleArrowFSWrapper,
)
from dlt_filesystem.source.router import (
    Carrier,
    blob_directives,
    determine_endpoint,
    parse_endpoint,
    parse_fragment,
    parse_uri,
    select_carrier,
    select_reader,
    source_selects_single_file,
    split_format_hint,
)
from dlt_filesystem.util.auth import parse_azure_blob_auth, s3_static_keys


@dataclass
class URITestCase:
    uri: str
    table: str
    expect_bucket: str
    expect_glob: str


test_cases: list[URITestCase] = [
    URITestCase("s3://", "bucket/file", "bucket", "file"),
    URITestCase("s3://bucket", "file", "bucket", "file"),
    URITestCase("s3://bucket/file", "", "bucket", "file"),
    URITestCase("s3://primary", "s3://secondary/file", "primary", "file"),
    URITestCase(
        "s3://primary", "s3://secondary/path/to/file", "primary", "path/to/file"
    ),
    URITestCase("s3://primary", "path/to/file", "primary", "path/to/file"),
    URITestCase("s3://", "s3://secondary/path/to/file", "secondary", "path/to/file"),
    URITestCase("s3://", "s3://bucket/file", "bucket", "file"),
    URITestCase("hdfs://host:8020/", "path/to/file", "host:8020", "path/to/file"),
    URITestCase("s3://bucket/", "file", "bucket", "file"),
    URITestCase("s3://", "s3://Bucket/file", "Bucket", "file"),
    URITestCase("s3://", "s3://user:pass@bucket/file", "bucket", "file"),
    URITestCase("sftp://", "sftp://host:22/file", "host", "file"),
]


@pytest.mark.parametrize("test_case", test_cases, ids=[case.uri for case in test_cases])
def test_parse_uri(test_case: URITestCase):
    """Parsing a source URI splits it into the expected bucket and file glob."""
    uri = urlparse(test_case.uri)
    (bucket, glob) = parse_uri(uri, test_case.table)
    assert bucket == test_case.expect_bucket
    assert glob == test_case.expect_glob


@pytest.mark.parametrize(
    ("uri", "table", "carrier"),
    [
        ("s3://bucket/file.csv", "", Carrier.URI),
        ("s3://bucket/file.csv", "other.csv", Carrier.URI),
        ("s3://bucket", "file.csv", Carrier.TABLE),
        ("s3://bucket/", "file.csv", Carrier.TABLE),
        ("s3://bucket//", "file.csv", Carrier.TABLE),
        ("s3://bucket", "  ", Carrier.URI),
        ("s3://bucket", None, Carrier.URI),
        ("s3://", "bucket/file.csv", Carrier.TABLE),
    ],
)
def test_select_carrier(uri: str, table: str | None, carrier: Carrier):
    """The URI path carries the selection when it names anything beyond `/`."""
    assert select_carrier(uri, table) is carrier
    assert select_carrier(urlparse(uri), table) is carrier


@pytest.mark.parametrize(
    ("uri", "table", "reader"),
    [
        # the reader follows the listed file, not the ignored table
        ("s3://bucket/a.csv", "b.parquet", "read_csv"),
        ("s3://bucket/a.csv", "users", "read_csv"),
        ("s3://", "bucket/b.parquet", "read_parquet"),
        # a URI directive wins on either carrier
        ("s3://bucket/data.txt#csv", "", "read_csv"),
        ("s3://bucket#csv", "data.txt", "read_csv"),
        ("s3://bucket/data.txt#jsonl", "x#csv", "read_jsonl"),
        # a table directive applies where the URI carries none
        ("s3://bucket/data.txt", "data.txt#csv_headless", "read_csv_headless"),
        # a hint value is not a file extension
        ("s3://", "bucket/book.xlsx#sheet_name=Q1.csv", "read_excel"),
        ("s3://bucket", "book.xlsx#sheet_name=Q1.csv", "read_excel"),
    ],
)
def test_select_reader(uri: str, table: str, reader: str):
    assert select_reader(uri, table) == reader


@pytest.mark.parametrize(
    ("uri", "table", "expected"),
    [
        (
            "s3://bucket/a.xlsx#sheet_name=uri",
            "x#sheet_name=table",
            (None, {"sheet_name": "uri"}),
        ),
        ("s3://bucket/a.xlsx", "x#sheet_name=table", (None, {"sheet_name": "table"})),
        (
            "s3://bucket/a.xlsx#sheet_name=uri",
            "x#xlsx&header=0",
            ("xlsx", {"sheet_name": "uri", "header": "0"}),
        ),
        ("s3://bucket/vendor#1/data.csv", "", (None, {})),
        ("s3://", "bucket/a.xlsx#sheet_name=table", (None, {"sheet_name": "table"})),
    ],
)
def test_blob_directives_read_the_uri_first_then_the_table(uri, table, expected):
    """Each directive comes from the URI when it carries one, else from the table."""
    assert blob_directives(urlparse(uri), table) == expected


@pytest.mark.parametrize(
    ("uri", "table", "expected"),
    [
        ("", "path/file.csv", True),
        ("", "path/*.csv", False),
        ("", "path/file?.csv", False),
        ("", "path/da?ta/y=1/*.csv", False),
        ("", "path/[ab].csv", False),
        ("", "path/**/*.csv", False),
        ("", "", False),
        ("", None, False),
        ("", "path/{a,b}.csv", True),
        ("", "path/no-extension#csv", True),
        ("", "path/file.csv#sheet_name=*", True),
        ("", "path/vendor#1/data.csv", True),
        ("", "path/vendor#1/*.csv", False),
        ("gs://", "bucket/file.csv", True),
        ("gs://primary", "gs://secondary/file.csv", True),
        ("gs://", "gs://bucket/*.csv", False),
        ("gs://", "gs://bucket/file.csv?token=secret", True),
        ("gs://bucket/file.csv", "", True),
        ("gs://bucket", "file.csv", True),
        ("s3://bucket/bar/baz?.csv", "ignored.csv", False),
        ("s3://bucket/bar/baz?.csv?token=secret", "ignored.csv", False),
        ("s3://bucket/file.csv?token=secret", "ignored.csv", True),
        ("s3://bucket/vendor#1/*.csv", "ignored.csv", False),
        ("dbfs:/Volumes/v/data.csv?host=https://adb.example.com", "", True),
        ("dbfs:/Volumes/v/*.csv?host=https://adb.example.com", "", False),
        ("s3://bucket?token=a/b", "", False),
    ],
)
def test_source_selects_single_file(uri: str, table: str | None, expected: bool):
    """Classification uses the unparsed carrier and strips valid directives."""
    assert source_selects_single_file(uri, table) is expected


@pytest.mark.parametrize(
    ("path", "endpoint"),
    [
        ("data.csv", "read_csv"),
        ("data.csv.gz", "read_csv"),
        ("data.jsonl", "read_jsonl"),
        ("data.jsonl.gz", "read_jsonl"),
        ("data.parquet", "read_parquet"),
        ("data.bson", "read_bson"),
        ("data.bson.gz", "read_bson"),
        ("data.csv_duckdb", "read_csv_duckdb"),
    ],
)
def test_parse_endpoint(path: str, endpoint: str):
    """A file extension maps to the expected reader name."""
    assert parse_endpoint(path) == endpoint


@pytest.mark.parametrize(
    ("table", "path", "endpoint"),
    [
        ("bucket/path/no-extension#csv", "path/no-extension", "read_csv"),
        (
            "bucket/path/no-extension#csv_headless",
            "path/no-extension",
            "read_csv_headless",
        ),
        ("bucket/path/no-extension#jsonl", "path/no-extension", "read_jsonl"),
        ("bucket/path/no-extension#parquet", "path/no-extension", "read_parquet"),
        ("bucket/path/no-extension#bson", "path/no-extension", "read_bson"),
        (
            "bucket/path/no-extension#csv_duckdb",
            "path/no-extension",
            "read_csv_duckdb",
        ),
    ],
)
def test_determine_endpoint_format_hint(table: str, path: str, endpoint: str):
    """An explicit `#format` hint selects the reader, overriding the extension."""
    assert determine_endpoint(table, path) == endpoint


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        ("path/file.csv#csv", ("path/file.csv", "csv")),
        ("path/no-extension#csv_headless", ("path/no-extension", "csv_headless")),
        # literal '#' in the path: trailing segment is not a known format
        ("path/vendor#1/data.csv", ("path/vendor#1/data.csv", None)),
        ("path/data#unknown", ("path/data#unknown", None)),
        ("path/file.csv", ("path/file.csv", None)),
    ],
)
def test_split_format_hint(table: str, expected: tuple[str, str | None]):
    """Splitting a table spec yields the path and any trailing format hint."""
    assert split_format_hint(table) == expected


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        # no fragment
        ("file.csv", ("file.csv", None, {})),
        # bare format hint preserved (unchanged from split_format_hint)
        ("file#csv", ("file", "csv", {})),
        ("path/no-extension#csv_headless", ("path/no-extension", "csv_headless", {})),
        # a single named hint
        ("book.xlsx#sheet_name=foo", ("book.xlsx", None, {"sheet_name": "foo"})),
        # multiple named hints
        (
            "book.xlsx#sheet_name=foo&header=0",
            ("book.xlsx", None, {"sheet_name": "foo", "header": "0"}),
        ),
        # format hint and named hint coexist in one fragment
        ("feed.dat#xlsx&sheet_name=foo", ("feed.dat", "xlsx", {"sheet_name": "foo"})),
        # empty value is kept (reader decides if "" means unset)
        ("book.xlsx#sheet_name=", ("book.xlsx", None, {"sheet_name": ""})),
        # '=' in the value: parse_qsl partitions on the first '=', not split
        ("book.xlsx#x=a=b", ("book.xlsx", None, {"x": "a=b"})),
        # percent-decoding of values
        (
            "book.xlsx#sheet_name=My%20Sheet",
            ("book.xlsx", None, {"sheet_name": "My Sheet"}),
        ),
        ("book.xlsx#sheet_name=R%26D", ("book.xlsx", None, {"sheet_name": "R&D"})),
        # duplicate key: last wins
        (
            "book.xlsx#sheet_name=foo&sheet_name=bar",
            ("book.xlsx", None, {"sheet_name": "bar"}),
        ),
        # trailing '&' is harmless separator noise
        ("book.xlsx#sheet_name=foo&", ("book.xlsx", None, {"sheet_name": "foo"})),
        # mixed valid hint + invalid bare token -> whole '#...' stays literal
        ("book.xlsx#sheet_name=foo&bad", ("book.xlsx#sheet_name=foo&bad", None, {})),
        # duplicate/conflicting bare formats -> literal
        ("feed.dat#csv&parquet", ("feed.dat#csv&parquet", None, {})),
        (
            "feed.dat#csv_duckdb&csv",
            ("feed.dat#csv_duckdb&csv", None, {}),
        ),
        # literal '#' in a path (trailing segment is neither hint nor format)
        ("/feeds/vendor#1/data.csv", ("/feeds/vendor#1/data.csv", None, {})),
        ("path/data#unknown", ("path/data#unknown", None, {})),
        # a bare trailing '#' interprets to nothing -> kept literal
        ("file.csv#", ("file.csv#", None, {})),
        # %23 forces a literal '#' that would otherwise look like a hint fragment
        ("book.xlsx%23sheet_name=foo", ("book.xlsx%23sheet_name=foo", None, {})),
    ],
)
def test_parse_fragment(spec: str, expected: tuple[str, str | None, dict[str, str]]):
    """Parsing a spec fragment yields the path, format hint, and named hints."""
    assert parse_fragment(spec) == expected


@pytest.mark.parametrize(
    "spec",
    [
        "path/file.csv#csv",
        "path/no-extension#csv_headless",
        "path/vendor#1/data.csv",
        "path/data#unknown",
        "path/file.csv",
    ],
)
def test_split_format_hint_matches_parse_fragment(spec: str):
    """split_format_hint stays a faithful (path, format) projection of parse_fragment."""
    path, fmt, _ = parse_fragment(spec)
    assert split_format_hint(spec) == (path, fmt)


@pytest.mark.parametrize(
    ("table", "path", "endpoint"),
    [
        # a literal '#' in the path must not be mistaken for a format hint;
        # the extension drives the reader instead
        ("bucket/vendor#1/data.csv", "vendor#1/data.csv", "read_csv"),
        ("bucket/weird#thing.jsonl", "weird#thing.jsonl", "read_jsonl"),
    ],
)
def test_determine_endpoint_literal_hash_in_path(table: str, path: str, endpoint: str):
    """A literal `#` in a path is not treated as a format hint."""
    assert determine_endpoint(table, path) == endpoint


def test_parse_endpoint_rejects_unsupported_format():
    """An unknown extension raises UnsupportedEndpointError."""
    with pytest.raises(UnsupportedEndpointError, match="Unsupported file format: bin"):
        parse_endpoint("data.bin")


def test_supported_file_format_message():
    """The supported-formats message lists the base formats in order."""
    # The base formats are always advertised, in order. Iterable-extra formats (msgpack, ...)
    # are appended only when their decoder is installed, so assert the stable base prefix.
    assert "S3 Source only supports file formats:" in supported_file_format_message(
        "S3"
    )


class FakeArrowS3Filesystem:
    """Enough of a native Arrow filesystem for construction-only source tests."""

    type_name = "s3"


@pytest.mark.parametrize(
    ("source", "scheme"),
    [(S3Source(), "s3"), (R2Source(), "r2")],
)
def test_s3_compatible_sources_map_uri_options_to_arrow(source, scheme):
    captured_kwargs = []

    def build_filesystem(**kwargs):
        captured_kwargs.append(kwargs)
        return FakeArrowS3Filesystem()

    with (
        patch("pyarrow.fs.S3FileSystem", side_effect=build_filesystem),
        patch("dlt_filesystem.source.core.resource_for_reader") as build_resource,
    ):
        source.dlt_source(
            f"{scheme}://bucket/data.csv?access_key_id=KEY"
            "&secret_access_key=SECRET&endpoint_url=http://localhost:9000"
            "&region=us-west-1",
            "",
        )

    assert captured_kwargs == [
        {
            "access_key": "KEY",
            "secret_key": "SECRET",
            "scheme": "http",
            "endpoint_override": "localhost:9000",
            "region": "us-west-1",
        }
    ]
    reference = build_resource.call_args.args[0]
    assert reference.bucket_url == f"{scheme}://bucket/"
    assert reference.fs.protocol == scheme
    assert reference.fs._strip_protocol(f"{scheme}://bucket/data.csv") == (
        "bucket/data.csv"
    )


def test_s3_source_rejects_endpoint_without_http_scheme():
    with pytest.raises(ValueError, match="Invalid endpoint_url"):
        S3Source().dlt_source(
            "s3://bucket/data.csv?access_key_id=KEY&secret_access_key=SECRET"
            "&endpoint_url=localhost:9000",
            "",
        )


def _arrow_kwargs_for(source, uri: str) -> list[dict]:
    """Build ``source`` from ``uri`` and return the kwargs Arrow's S3 client got."""
    captured_kwargs: list[dict] = []

    def build_filesystem(**kwargs):
        captured_kwargs.append(kwargs)
        return FakeArrowS3Filesystem()

    with (
        patch("pyarrow.fs.S3FileSystem", side_effect=build_filesystem),
        patch("dlt_filesystem.source.core.resource_for_reader"),
    ):
        source.dlt_source(uri, "")
    return captured_kwargs


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", {}),
        ("?region=eu-west-1", {"region": "eu-west-1"}),
        (
            "?endpoint_url=http://localhost:9000&region=eu-west-1",
            {
                "scheme": "http",
                "endpoint_override": "localhost:9000",
                "region": "eu-west-1",
            },
        ),
    ],
)
def test_s3_source_leaves_the_keys_to_the_default_chain_when_none_is_named(
    query, expected
):
    """No key in the URI: Arrow resolves credentials, session token included."""
    assert _arrow_kwargs_for(S3Source(), f"s3://bucket/data.csv{query}") == [expected]


@pytest.mark.parametrize(
    ("query", "missing"),
    [
        ("access_key_id=", "access_key_id"),
        ("access_key_id=&secret_access_key=", "access_key_id"),
        ("access_key_id=&endpoint_url=http://localhost:9000", "access_key_id"),
        ("secret_access_key=&region=eu-west-1", "access_key_id"),
        ("access_key_id=KEY", "secret_access_key"),
        ("access_key_id=KEY&secret_access_key=", "secret_access_key"),
        (
            "secret_access_key=SECRET&endpoint_url=http://localhost:9000",
            "access_key_id",
        ),
        ("aws_access_key_id=KEY&aws_secret_access_key=SECRET", "access_key_id"),
        ("session_token=TOKEN", "access_key_id"),
        ("aws_access_key_id=KEY", "access_key_id"),
        ("aws_secret_access_key=SECRET", "access_key_id"),
        ("aws_session_token=TOKEN", "access_key_id"),
        ("endpoint_url=", "endpoint_url"),
        ("endpoint_url=&region=eu-west-1", "endpoint_url"),
        ("endpoint_url=http://localhost:9000&region=", "region"),
    ],
)
def test_s3_source_refuses_a_named_key_that_is_blank_or_alone(query, missing):
    with pytest.raises(MissingConnectorOption, match=f"^{missing} is required"):
        S3Source().dlt_source(f"s3://bucket/data.csv?{query}", "")


@pytest.mark.parametrize(
    ("query", "unknown"),
    [
        ("endpont_url=http://localhost:4566", "endpont_url"),
        ("endpoint=http://localhost:4566", "endpoint"),
        ("regoin=eu-west-1", "regoin"),
        ("regoin=", "regoin"),
        ("endpoint_url=http://localhost:9000&Region=eu-west-1", "Region"),
        ("access_key=KEY&secret_key=SECRET", "access_key, secret_key"),
        ("endpoint_url=&layout=x", "layout"),
    ],
)
def test_s3_source_refuses_an_unknown_option_without_keys(query, unknown):
    """Without keys the default chain supplies them, so a misspelled option would
    otherwise be dropped and the read run against AWS's own endpoint and region."""
    with pytest.raises(
        UnknownConnectorOption,
        match=rf"^S3 does not recognise the URI option\(s\) {unknown}\. ",
    ):
        S3Source().dlt_source(f"s3://bucket/data.csv?{query}", "")


@pytest.mark.parametrize(
    ("query", "unknown"),
    [
        ("endpont_url=http://x:1", "endpont_url"),
        ("session_token=TOKEN", "session_token"),
        ("aws_session_token=TOKEN", "aws_session_token"),
        ("foo=bar", "foo"),
        ("Region=eu-west-1", "Region"),
        ("layout=x", "layout"),
    ],
)
def test_s3_source_refuses_an_unknown_option_beside_both_keys(query, unknown):
    """With keys the URI reads only them, the endpoint and the region, so anything
    else would be dropped and the read sent to AWS with keys meant elsewhere."""
    with pytest.raises(
        UnknownConnectorOption,
        match=rf"^S3 does not recognise the URI option\(s\) {unknown}\. With keys",
    ):
        S3Source().dlt_source(
            f"s3://bucket/data.csv?access_key_id=KEY&secret_access_key=SECRET&{query}",
            "",
        )


@pytest.mark.parametrize(
    ("query", "missing"),
    [("endpoint_url=", "endpoint_url"), ("region=", "region")],
)
def test_s3_source_refuses_a_blank_endpoint_or_region_beside_both_keys(query, missing):
    with pytest.raises(MissingConnectorOption, match=f"^{missing} is required"):
        S3Source().dlt_source(
            f"s3://bucket/data.csv?access_key_id=KEY&secret_access_key=SECRET&{query}",
            "",
        )


@pytest.mark.parametrize(
    "query",
    [
        "filesystem_incremental=true",
        "column_types=" + quote('{"id": "bigint"}'),
        "reader_hints=" + quote('{"header": 0}'),
    ],
)
def test_s3_source_with_keys_still_ignores_this_packages_run_options(query):
    """The S3 source takes these from its keyword arguments only; beside keys the
    query copy is neither refused nor read, as before."""
    with (
        patch("pyarrow.fs.S3FileSystem", return_value=FakeArrowS3Filesystem()),
        patch("dlt_filesystem.source.core.resource_for_reader") as build_resource,
    ):
        S3Source().dlt_source(
            f"s3://bucket/data.csv?access_key_id=KEY&secret_access_key=SECRET&{query}",
            "",
        )
    reference = build_resource.call_args.args[0]
    assert reference.filesystem_incremental is False
    assert reference.column_types is None
    assert reference.hints == {}


def test_r2_source_with_keys_still_ignores_unknown_options():
    """R2 offers no option names to check, so it keeps the strict both-keys rule."""
    assert _arrow_kwargs_for(
        R2Source(),
        "r2://bucket/data.csv?access_key_id=KEY&secret_access_key=SECRET"
        "&session_token=TOKEN&foo=bar",
    ) == [{"access_key": "KEY", "secret_key": "SECRET"}]


def test_unknown_connector_option_is_a_missing_connector_option():
    """Callers that handle an unusable set of URI options catch both refusals."""
    assert issubclass(UnknownConnectorOption, MissingConnectorOption)


def test_s3_static_keys_validates_keys_a_caller_passes_without_naming_them():
    """A caller whose names disagree with its params still gets the pair checked."""
    assert s3_static_keys({}, named_options=frozenset()) is None
    with pytest.raises(MissingConnectorOption, match="^secret_access_key is required"):
        s3_static_keys({"access_key_id": ["KEY"]}, named_options=frozenset())


@pytest.mark.parametrize(
    "query", ["", "?endpoint_url=https://account.r2.cloudflarestorage.com"]
)
def test_r2_source_still_requires_both_keys(query):
    """The AWS default chain finds AWS credentials, which R2 does not accept."""
    with pytest.raises(MissingConnectorOption, match="^access_key_id is required"):
        R2Source().dlt_source(f"r2://bucket/data.csv{query}", "")


def test_s3_source_rejects_endpoint_with_path_prefix():
    with pytest.raises(ValueError, match="must not include a path"):
        S3Source().dlt_source(
            "s3://bucket/data.csv?access_key_id=KEY&secret_access_key=SECRET"
            "&endpoint_url=https://gateway.example.com/s3/",
            "",
        )


@pytest.mark.parametrize(
    ("wrapper_class", "scheme"),
    [(_S3CompatibleArrowFSWrapper, "s3"), (_R2ArrowFSWrapper, "r2")],
)
@pytest.mark.parametrize("key", ["vendor#1/data.csv", "odd?name.csv"])
def test_s3_compatible_wrapper_preserves_url_delimiters_in_keys(
    wrapper_class, scheme, key
):
    fs = wrapper_class(FakeArrowS3Filesystem())

    assert fs._strip_protocol(f"{scheme}://bucket/{key}") == f"bucket/{key}"


@pytest.mark.parametrize(
    ("connection_string", "expected_account", "expected_host"),
    [
        (
            "AccountName=keyaccount;AccountKey=a2V5",
            "keyaccount",
            "https://keyaccount.blob.core.windows.net/",
        ),
        (
            "DefaultEndpointsProtocol=https;AccountName=sasaccount;"
            "SharedAccessSignature=sv=2023-01-03&ss=b&sig=a%2Fb%2Bc%3D;"
            "EndpointSuffix=core.windows.net",
            "sasaccount",
            "https://sasaccount.blob.core.windows.net/",
        ),
        (
            "AccountName=customaccount;AccountKey=a2V5;"
            "BlobEndpoint=http://127.0.0.1:10000/customaccount;",
            "customaccount",
            "http://127.0.0.1:10000/customaccount/",
        ),
        (
            "AccountName=customsas;SharedAccessSignature=sv=2023-01-03&sig=SECRET;"
            "BlobEndpoint=http://127.0.0.1:10000/customsas;",
            "customsas",
            "http://127.0.0.1:10000/customsas/",
        ),
        (
            "SharedAccessSignature=sv=2023-01-03&sig=SECRET;"
            "BlobEndpoint=https://custom.example/accounts/anonymous;",
            None,
            "https://custom.example/accounts/anonymous/",
        ),
        (
            "UseDevelopmentStorage=true",
            "devstoreaccount1",
            "http://127.0.0.1:10000/devstoreaccount1/",
        ),
        (
            "defaultendpointsprotocol=https;accountname=lowercase;"
            "accountkey=a2V5;endpointsuffix=core.windows.net;",
            "lowercase",
            "https://lowercase.blob.core.windows.net/",
        ),
    ],
)
def test_azure_connection_string_resolves_storage_identity(
    connection_string, expected_account, expected_host
):
    auth = parse_azure_blob_auth({"connection_string": [connection_string]})

    assert auth.account_name == expected_account
    assert auth.account_host == expected_host
    assert auth.connection_string == connection_string
    assert auth.account_host is not None
    assert "SECRET" not in auth.account_host
    assert "SECRET" not in repr(auth)


@pytest.mark.parametrize(
    "connection_string",
    [
        "AccountName=account;AccountKey=SECRET;Malformed",
        "AccountName=first;accountname=second;AccountKey=SECRET",
    ],
)
def test_azure_connection_string_rejects_malformed_or_conflicting_fields(
    connection_string,
):
    with pytest.raises(ValueError, match="Invalid Azure connection_string") as exc_info:
        parse_azure_blob_auth({"connection_string": [connection_string]})

    assert "SECRET" not in str(exc_info.value)


class FakeArrowAzureFilesystem:
    """Enough of a native Arrow filesystem for construction-only source tests."""

    type_name = "abfs"


def _azure_source_reference(uri: str, table: str = "container/*.csv"):
    """Build one Azure source, capturing the Arrow constructor keywords."""
    captured_kwargs = []

    def build_filesystem(**kwargs):
        captured_kwargs.append(kwargs)
        return FakeArrowAzureFilesystem()

    with (
        patch("pyarrow.fs.AzureFileSystem", side_effect=build_filesystem),
        patch("dlt_filesystem.source.core.resource_for_reader") as build_resource,
    ):
        AzureSource().dlt_source(uri, table, filesystem_incremental=True)

    assert len(captured_kwargs) == 1
    return build_resource.call_args.args[0], captured_kwargs[0]


def _azure_connection_string_reference(connection_string):
    reference, _ = _azure_source_reference(
        f"az://?connection_string={quote(connection_string, safe='')}"
    )
    return reference


def test_azure_connection_string_accounts_use_distinct_incremental_resources():
    first = _azure_connection_string_reference(
        "AccountName=first;AccountKey=FIRST_SECRET"
    )
    second = _azure_connection_string_reference(
        "AccountName=second;AccountKey=SECOND_SECRET"
    )

    assert first.storage_namespace == "azure:first:first.blob.core.windows.net"
    assert second.storage_namespace == "azure:second:second.blob.core.windows.net"
    assert first.incremental_resource_name != second.incremental_resource_name
    assert first.storage_namespace != "azure::azure-public"
    assert "SECRET" not in first.storage_namespace
    assert "SECRET" not in second.storage_namespace


AZURITE_KEY = (
    "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr"
    "/KBHBeksoGMGw=="
)


@pytest.mark.parametrize(
    ("connection_string", "expected"),
    [
        pytest.param(
            "AccountName=keyaccount;AccountKey=a2V5",
            {
                "account_name": "keyaccount",
                "account_key": "a2V5",
                "blob_storage_authority": ".blob.core.windows.net",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".dfs.core.windows.net",
                "dfs_storage_scheme": "https",
            },
            id="shared-key",
        ),
        pytest.param(
            "DefaultEndpointsProtocol=https;AccountName=sasaccount;"
            "SharedAccessSignature=sv=2023-01-03&ss=b&sig=a%2Fb%2Bc%3D;"
            "EndpointSuffix=core.windows.net",
            {
                "account_name": "sasaccount",
                "sas_token": "?sv=2023-01-03&ss=b&sig=a%2Fb%2Bc%3D",
                "blob_storage_authority": ".blob.core.windows.net",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".dfs.core.windows.net",
                "dfs_storage_scheme": "https",
            },
            id="sas",
        ),
        pytest.param(
            "AccountName=sovereign;AccountKey=a2V5;EndpointSuffix=core.chinacloudapi.cn",
            {
                "account_name": "sovereign",
                "account_key": "a2V5",
                "blob_storage_authority": ".blob.core.chinacloudapi.cn",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".dfs.core.chinacloudapi.cn",
                "dfs_storage_scheme": "https",
            },
            id="sovereign-suffix",
        ),
        pytest.param(
            "UseDevelopmentStorage=true",
            {
                "account_name": "devstoreaccount1",
                "account_key": AZURITE_KEY,
                "blob_storage_authority": "127.0.0.1:10000",
                "blob_storage_scheme": "http",
                "dfs_storage_authority": "127.0.0.1:10000",
                "dfs_storage_scheme": "http",
            },
            id="development-storage",
        ),
        pytest.param(
            "AccountName=emulated;SharedAccessSignature=sv=2023-01-03&sig=SECRET;"
            "BlobEndpoint=http://127.0.0.1:10000/emulated;",
            {
                "account_name": "emulated",
                "sas_token": "?sv=2023-01-03&sig=SECRET",
                "blob_storage_authority": "127.0.0.1:10000",
                "blob_storage_scheme": "http",
                "dfs_storage_authority": "127.0.0.1:10000",
                "dfs_storage_scheme": "http",
            },
            id="path-style-sas",
        ),
    ],
)
def test_azure_connection_string_credentials_reach_arrow(connection_string, expected):
    """Arrow takes no connection string, so its fields are handed over instead."""
    _, kwargs = _azure_source_reference(
        f"az://?connection_string={quote(connection_string, safe='')}"
    )

    assert kwargs == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        pytest.param(
            "account_name=acct&account_key=a2V5",
            {"account_name": "acct", "account_key": "a2V5"},
            id="account-key",
        ),
        pytest.param(
            "account_name=acct&sas_token=sv%3D2023-01-03%26sig%3Dabc",
            {"account_name": "acct", "sas_token": "?sv=2023-01-03&sig=abc"},
            id="sas-token",
        ),
        pytest.param(
            "account_name=acct&tenant_id=TENANT&client_id=CLIENT&client_secret=SECRET",
            {
                "account_name": "acct",
                "tenant_id": "TENANT",
                "client_id": "CLIENT",
                "client_secret": "SECRET",
            },
            id="service-principal",
        ),
        pytest.param(
            "account_name=acct&account_key=a2V5&account_host=acct.blob.core.chinacloudapi.cn",
            {
                "account_name": "acct",
                "account_key": "a2V5",
                "blob_storage_authority": ".blob.core.chinacloudapi.cn",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".dfs.core.chinacloudapi.cn",
                "dfs_storage_scheme": "https",
            },
            id="account-host-suffix",
        ),
        pytest.param(
            # A Private Link name carries the service label a label in, so the
            # sibling is a substitution rather than a prefix.
            "account_name=acct&account_key=a2V5"
            "&account_host=acct.privatelink.blob.core.windows.net",
            {
                "account_name": "acct",
                "account_key": "a2V5",
                "blob_storage_authority": ".privatelink.blob.core.windows.net",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".privatelink.dfs.core.windows.net",
                "dfs_storage_scheme": "https",
            },
            id="account-host-private-link",
        ),
        pytest.param(
            "account_name=acct&account_key=a2V5"
            "&account_host=acct.privatelink.dfs.core.windows.net",
            {
                "account_name": "acct",
                "account_key": "a2V5",
                "blob_storage_authority": ".privatelink.blob.core.windows.net",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".privatelink.dfs.core.windows.net",
                "dfs_storage_scheme": "https",
            },
            id="account-host-private-link-gen2",
        ),
        pytest.param(
            # A suffix naming no service serves both as it is.
            "account_name=acct&account_key=a2V5&account_host=acct.storage.example.com",
            {
                "account_name": "acct",
                "account_key": "a2V5",
                "blob_storage_authority": ".storage.example.com",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".storage.example.com",
                "dfs_storage_scheme": "https",
            },
            id="account-host-unlabelled-suffix",
        ),
        pytest.param(
            # A Gen2 host names the Data Lake service, whose Blob sibling arrow
            # still needs, because it reaches a flat-namespace account there.
            "account_name=acct&account_key=a2V5&account_host=acct.dfs.core.windows.net",
            {
                "account_name": "acct",
                "account_key": "a2V5",
                "blob_storage_authority": ".blob.core.windows.net",
                "blob_storage_scheme": "https",
                "dfs_storage_authority": ".dfs.core.windows.net",
                "dfs_storage_scheme": "https",
            },
            id="account-host-gen2",
        ),
        pytest.param(
            "account_name=acct&account_key=a2V5&account_host=http%3A%2F%2F127.0.0.1%3A10000%2Facct",
            {
                "account_name": "acct",
                "account_key": "a2V5",
                "blob_storage_authority": "127.0.0.1:10000",
                "blob_storage_scheme": "http",
                "dfs_storage_authority": "127.0.0.1:10000",
                "dfs_storage_scheme": "http",
            },
            id="account-host-path-style",
        ),
    ],
)
def test_azure_uri_fields_reach_arrow(query, expected):
    """Every credential mode the connector accepts maps onto an arrow keyword."""
    _, kwargs = _azure_source_reference(f"az://?{query}")

    assert kwargs == expected


@pytest.mark.parametrize(
    "query",
    [
        "account_name=acct&account_key=a2V5",
        "account_name=acct&sas_token=sv%3D2023-01-03%26sig%3Dabc",
        "account_name=acct&tenant_id=TENANT&client_id=CLIENT&client_secret=SECRET",
        "account_name=acct&account_key=a2V5&account_host=acct.blob.core.chinacloudapi.cn",
        "account_name=acct&account_key=a2V5"
        "&account_host=acct.privatelink.blob.core.windows.net",
        "account_name=devstoreaccount1&account_key=a2V5"
        "&account_host=http%3A%2F%2F127.0.0.1%3A10000%2Fdevstoreaccount1",
    ],
)
def test_azure_arrow_keywords_are_accepted_by_pyarrow(query):
    """The mapped keywords are pinned against pyarrow, not against a stand-in.

    A construction spy proves the mapping; only the real class proves the names,
    and Arrow rejects an unknown keyword rather than ignoring it.
    """
    with patch("dlt_filesystem.source.core.resource_for_reader") as build_resource:
        AzureSource().dlt_source(f"az://?{query}", "container/*.csv")

    assert build_resource.call_args.args[0].fs.protocol == "az"


def test_azure_source_rejects_api_version():
    """Arrow pins the API version its bundled SDK speaks, with no override."""
    with pytest.raises(ValueError, match="api_version is not supported"):
        AzureSource().dlt_source(
            "az://?account_name=acct&account_key=a2V5&api_version=2025-11-05",
            "container/*.csv",
        )


def test_azure_connection_string_without_an_account_name_is_rejected():
    """Arrow addresses a storage account by name, so an endpoint alone cannot serve."""
    connection_string = (
        "SharedAccessSignature=sv=2023-01-03&sig=SECRET;"
        "BlobEndpoint=https://custom.example/accounts/anonymous;"
    )
    with pytest.raises(ValueError, match="Azure needs an account name") as exc_info:
        AzureSource().dlt_source(
            f"az://?connection_string={quote(connection_string, safe='')}",
            "container/*.csv",
        )

    assert "SECRET" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("account_host", "match"),
    [
        pytest.param("ftp://acct.blob.core.windows.net", "hostname", id="scheme"),
        pytest.param(
            "user:pw@acct.blob.core.windows.net", "hostname", id="credentials"
        ),
        pytest.param(
            "acct.blob.core.windows.net?sv=1", "query or fragment", id="query"
        ),
        pytest.param(
            "acct.blob.core.windows.net#frag", "query or fragment", id="fragment"
        ),
        pytest.param(
            "http://127.0.0.1:10000/other", "must end in", id="foreign-account-path"
        ),
        pytest.param(
            "other.blob.core.windows.net", "must start in", id="foreign-account-host"
        ),
    ],
)
def test_azure_source_rejects_invalid_account_host(account_host, match):
    """The endpoint rules S3 applies transfer, though arrow's Azure shape differs."""
    with pytest.raises(ValueError, match=match):
        AzureSource().dlt_source(
            f"az://?account_name=acct&account_key=a2V5"
            f"&account_host={quote(account_host, safe='')}",
            "container/*.csv",
        )


@pytest.mark.parametrize("scheme", ["az", "adls", "abfss"])
@pytest.mark.parametrize("key", ["vendor#1/data.csv", "odd?name.csv"])
def test_azure_wrapper_preserves_url_delimiters_in_blob_names(scheme, key):
    """A blob name may contain `?` and `#`, which are not URL delimiters here."""
    fs = _AzureArrowFSWrapper(FakeArrowAzureFilesystem())

    assert fs._strip_protocol(f"{scheme}://container/{key}") == f"container/{key}"


@pytest.mark.parametrize(
    "supplied",
    ["sv=2023-01-03&sig=abc", "?sv=2023-01-03&sig=abc"],
    ids=["bare", "already-delimited"],
)
def test_azure_sas_token_carries_the_delimiter_arrow_needs(supplied):
    """Arrow appends the token to the account URL, so it has to open a query.

    Without the `?` every request lands the token in the URL path and fails as a
    malformed resource name, whichever carrier the token arrived on.
    """
    _, kwargs = _azure_source_reference(
        f"az://?account_name=acct&sas_token={quote(supplied, safe='')}"
    )

    assert kwargs["sas_token"] == "?sv=2023-01-03&sig=abc"  # noqa: S105


def test_azure_connection_string_dfs_endpoint_is_used_as_given():
    """A string that names the Data Lake endpoint is not second-guessed.

    Arrow reaches a hierarchical-namespace account through the Data Lake
    endpoint, and a custom host is not derivable from the Blob one.
    """
    connection_string = (
        "AccountName=acct;AccountKey=a2V5;"
        "BlobEndpoint=https://gateway.example/blob/acct;"
        "DfsEndpoint=https://gateway.example/dfs/acct;"
    )
    _, kwargs = _azure_source_reference(
        f"az://?connection_string={quote(connection_string, safe='')}"
    )

    assert kwargs == {
        "account_name": "acct",
        "account_key": "a2V5",
        "blob_storage_authority": "gateway.example/blob",
        "blob_storage_scheme": "https",
        "dfs_storage_authority": "gateway.example/dfs",
        "dfs_storage_scheme": "https",
    }


def test_azure_connection_string_dfs_endpoint_is_validated_by_name():
    """A rejected endpoint says which field it came from, not just that one failed."""
    connection_string = (
        "AccountName=acct;AccountKey=a2V5;"
        "BlobEndpoint=https://acct.blob.core.windows.net;"
        "DfsEndpoint=https://other.dfs.core.windows.net;"
    )
    with pytest.raises(ValueError, match="Invalid DfsEndpoint"):
        AzureSource().dlt_source(
            f"az://?connection_string={quote(connection_string, safe='')}",
            "container/*.csv",
        )


def test_ftp_receives_the_decoded_uri_credentials():
    with (
        patch("fsspec.implementations.ftp.FTPFileSystem") as ftp,
        patch("dlt_filesystem.source.core.resource_for_reader", lambda ref: ref),
    ):
        FTPSource().dlt_source("ftp://user%40corp:p%2Fw@host/x.csv", "")

    ftp.assert_called_once()
    assert ftp.call_args.kwargs["username"] == "user@corp"
    assert ftp.call_args.kwargs["password"] == "p/w"  # noqa: S105


def _sftp_connection(uri: str) -> dict:
    with (
        patch("fsspec.filesystem") as filesystem,
        patch("dlt_filesystem.source.core.resource_for_reader", lambda ref: ref),
    ):
        SFTPSource().dlt_source(uri, "/*.csv")
    filesystem.assert_called_once()
    return dict(filesystem.call_args.kwargs)


def test_sftp_receives_the_decoded_uri_credentials():
    received = _sftp_connection("sftp://user%40corp:p%2Fw%40rd@sftp.example:22")

    assert received["username"] == "user@corp"
    assert received["password"] == "p/w@rd"  # noqa: S105


@pytest.mark.parametrize(
    ("uri", "username", "password"),
    [
        ("sftp://sftp.example:22", None, None),
        ("sftp://alice@sftp.example:22", "alice", None),
        ("sftp://alice:@sftp.example:22", "alice", ""),
    ],
)
def test_sftp_absent_credentials_stay_absent(uri, username, password):
    received = _sftp_connection(uri)

    assert received["username"] == username
    assert received["password"] == password


def _databricks_reference(uri: str, table: str = "dir/x.csv", **kwargs):
    spy = MagicMock()
    with (
        patch.object(DatabricksSource, "fs_class", property(lambda self: spy)),
        patch("dlt_filesystem.source.core.resource_for_reader", lambda ref: ref),
    ):
        ref = DatabricksSource().dlt_source(uri, table, **kwargs)
    spy.assert_called_once()
    return ref, spy


def test_databricks_builds_on_a_portless_ipv6_host():
    ref, _ = _databricks_reference("dbfs://[2001:db8::1]")

    assert ref.storage_namespace == "databricks:host:[2001:db8::1]"


def test_databricks_receives_the_decoded_uri_password():
    _, spy = _databricks_reference("dbfs://alice:p%40ss@host.example")

    assert spy.call_args.kwargs["password"] == "p@ss"  # noqa: S105


def test_databricks_encoded_password_keeps_its_identity():
    """The raw netloc is in `file_glob`; decoding must not change what it hashes."""
    ref, _ = _databricks_reference("dbfs://alice:p%40ss@host.example")

    assert ref.file_glob == "alice:p%40ss@host.example/dir/x.csv"
    assert (
        ref.incremental_resource_name == "filesystem_2ef26a1d258abd3ad0f559c8ab218ed4"
    )


def test_databricks_keyword_keeps_a_literal_percent_and_the_identity():
    """The migration path for a literal `%`: keep the URI, pass the keyword."""
    ref, spy = _databricks_reference("dbfs://a%40b:pw@host.example", username="a%40b")

    assert spy.call_args.kwargs["username"] == "a%40b"
    assert (
        ref.incremental_resource_name == "filesystem_1414d17094f07f34ce4fb107cb2f141f"
    )
