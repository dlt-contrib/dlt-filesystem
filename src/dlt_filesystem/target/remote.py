import abc
import base64
import json
from typing import AbstractSet, Optional
from urllib.parse import parse_qs, urlparse

import dlt.destinations.impl.filesystem.filesystem
from dlt.common.configuration.specs import (
    AwsCredentials,
    AzureCredentials,
    AzureServicePrincipalCredentials,
    CredentialsWithDefault,
    GcpOAuthCredentials,
)
from dlt.common.storages.configuration import FileSystemCredentials

from dlt_filesystem.error import MissingConnectorOption, UnusedConnectorCredential
from dlt_filesystem.util.auth import (
    parse_azure_blob_auth,
    query_option_names,
    s3_static_keys,
)


class BlobStorageDestination(abc.ABC):
    def supports_multiple_tables(self) -> bool:
        """The current blob destination contract addresses one table path."""
        return False

    @abc.abstractmethod
    def credentials(
        self, params: dict, *, named_options: Optional[AbstractSet[str]] = None
    ) -> FileSystemCredentials:
        """Build credentials for the blob storage destination.

        ``named_options`` is every storage option the raw query names, blank ones
        included (see ``query_option_names``), without ``layout``, or ``None`` when
        the caller has only the parsed ``params``. A protocol that can tell a missing
        key from a blank one uses it; the others ignore it.
        """
        pass

    @property
    @abc.abstractmethod
    def protocol(self) -> str:
        """The protocol used for the blob storage destination."""
        pass

    def dlt_dest(self, uri: str, **kwargs):
        parsed_uri = urlparse(uri)
        params = parse_qs(parsed_uri.query)
        # layout shapes the written paths, not the credentials, so a query carrying
        # only a layout still leaves the credentials to dlt.
        layout = params.pop("layout", [None])[0]
        # parse_qs drops blank values, so `access_key_id=` would read as no query at all
        named_options = query_option_names(parsed_uri.query)
        named = any(key != "layout" for key in named_options)

        dest_table = kwargs["dest_table"]

        # a host names the bucket, so only a hostless URI needs one in the table
        if parsed_uri.netloc:
            dest_table = dest_table.strip("/ ")
        else:
            dest_table = self.validate_table(dest_table)

        table_parts = dest_table.split("/")

        if parsed_uri.path.strip("/"):
            path_parts = parsed_uri.path.strip("/ ").split("/")
            table_parts = path_parts + table_parts

        if parsed_uri.netloc:
            table_parts.insert(0, parsed_uri.netloc.strip())

        base_path = "/".join(table_parts[:-1])

        opts = {
            "bucket_url": f"{self.protocol}://{base_path}",
            # supresses dlt warnings about dataset name normalization.
            # we don't use dataset names in S3 so it's fine to disable this.
            "enable_dataset_name_normalization": False,
            **self.destination_options(
                params, named=named, named_options=named_options
            ),
        }
        if layout is not None:
            opts["layout"] = layout

        return BlobFS(**opts)  # type: ignore

    def destination_options(
        self,
        params: dict,
        *,
        named: bool = False,
        named_options: Optional[AbstractSet[str]] = None,
    ) -> dict:
        """Build the dlt filesystem options this protocol derives from URI query params.

        ``params`` is the ``urllib.parse.parse_qs`` output. The return value carries
        ``credentials``, and ``kwargs`` where the protocol forwards anything dlt does
        not model, ready to splat into a filesystem destination.

        An empty query returns no options, so the caller omits ``credentials`` and dlt
        resolves them as it does for a bare bucket URL: from the cloud SDK's default
        chain (boto, Application Default Credentials, ``DefaultAzureCredential`` once an
        account name resolves), and from its config providers under the section of the
        destination the options are splatted into. For the one ``dlt_dest`` builds that
        is ``destination.BlobFS`` (``[destination.BlobFS.credentials]`` in TOML, where
        the case matters, or ``DESTINATION__BLOBFS__CREDENTIALS__...`` in the
        environment); for ``dlt.destinations.filesystem`` it is
        ``destination.filesystem``. A non-empty query is checked instead for the URI
        options its protocol requires, and a missing one raises
        ``MissingConnectorOption`` naming it or its alternatives, because a URI that
        carries half a credential asked for that credential to be used. S3 needs
        both keys once either is named, or once any spelling the URI does not take
        is (``aws_access_key_id``, ``aws_secret_access_key``, ``aws_session_token``,
        ``session_token``). It never reads a session token from the URI: with
        ``named_options`` given, one beside both keys is refused like any other
        option the URI does not take, and without it one is ignored. The
        ``named_options`` paragraph below covers which other options an S3 query
        may name, with or without keys. GCS needs ``credentials_path`` or
        ``credentials_base64``, and Azure needs a ``connection_string``, or
        ``account_name`` with ``account_key``, ``sas_token`` or the whole
        service-principal triplet. A value given in a form this cannot use fails here
        too, for instance conflicting Azure credentials (both ``account_key`` and
        ``sas_token``, either of them beside a service-principal field, or a
        ``connection_string`` beside
        any account or credential option, though ``api_version`` may accompany it),
        a ``connection_string`` Azure cannot parse, or an S3 ``endpoint_url`` whose
        scheme or network location parses empty, which raise ``ValueError``, and GCS
        credentials that cannot be read or decoded, which raise the underlying read
        or decode error.

        Other fields the URI leaves unset are not checked. The credentials this
        builds are left for dlt to resolve, so such a field (an S3 session token or
        region, an Azure account host, a field the decoded GCS JSON lacks) is still
        filled from the same config section, and a value the URI sets wins over a
        configured one. The identity of decoded GCS JSON is the exception: when the
        load resolves the destination, the ``BlobFS`` that ``dlt_dest`` returns
        raises ``UnusedConnectorCredential`` if dlt would load with Google's
        Application Default Credentials, or with a service account whose
        ``client_email``, or an OAuth user whose ``refresh_token``, the JSON does not
        set. dlt resolves whichever member of its credentials union the config can
        complete, whatever type the JSON has, so config fields could otherwise
        supply the whole identity. JSON whose only credential is an access
        ``token`` is refused too, since the GCS filesystem drops it. Where nothing
        completes the JSON, dlt raises its own missing-configuration error. That
        check belongs to the
        ``BlobFS`` instance ``dlt_dest`` built: these options splatted into another
        destination, a credential set only in the config, and a ``BlobFS`` dlt
        rebuilds from saved pipeline state keep dlt's fallback, and the rebuilt one
        carries no URI credential to protect.
        An Azure ``connection_string`` is the exception: it is forwarded
        to the filesystem as given, and the credentials dlt receives for it are
        already marked resolved, so dlt fills in nothing.

        ``named`` marks a query that named an option ``parse_qs`` dropped for its blank
        value (``access_key_id=``). It is checked the same way, so a blank required
        option is reported missing rather than replaced by the environment's
        credentials. A blank optional one counts as unset, as ``account_host=`` does,
        and a blank alternative beside a given one (``credentials_path=`` with
        ``credentials_base64``) is ignored. On an S3 query with ``named_options``
        given, a blank ``endpoint_url`` or ``region`` is refused instead, with or
        without keys.

        ``named_options`` is every option the raw query names, blank ones included.
        ``layout`` is dropped from it here, since it shapes the written paths rather
        than the storage connection. With it, S3 tells a query that names no key
        (``s3://?endpoint_url=...``, ``s3://?region=...``) from one that names a
        blank key: the first builds credentials that carry the endpoint and region
        and leave the keys to the default chain, the second is refused, and so is a
        query, with or without keys, that names any other option (beside both keys,
        ``filesystem_incremental``, ``column_types`` and ``reader_hints`` are let
        through, and the destination does not use them). Without it (``None``) a
        non-empty S3 query needs both keys, as it always has, and no other option is
        refused by name, though an ``endpoint_url`` is still checked as above.
        """
        if not params and not named:
            return {}

        if named_options is not None:
            named_options = frozenset(named_options) - {"layout"}
        options: dict = {
            "credentials": self.credentials(params, named_options=named_options)
        }
        filesystem_kwargs = self.filesystem_kwargs(params)
        if filesystem_kwargs:
            options["kwargs"] = filesystem_kwargs
        return options

    def filesystem_kwargs(self, params: dict) -> dict:
        """Return extra fsspec constructor arguments for the destination."""
        return {}

    def validate_table(self, table: str):
        table = table.strip("/ ")
        if len(table.split("/")) < 2:
            raise ValueError("Table name must be in the format {bucket-name}/{path}")
        return table

    def dlt_run_params(self, uri: str, table: str, **kwargs):
        table_parts = table.strip("/ ").split("/")
        return {
            "table_name": table_parts[-1].strip(),
        }

    def post_load(self) -> None:  # noqa: B027
        # Blob-storage destinations write the dlt layout directly to the bucket;
        # unlike Athena/Clickhouse there is no follow-up fixup to run. The hook
        # is required by DestinationProtocol (run_ingest calls it directly), so
        # it must exist as a concrete no-op default that subclasses inherit
        # (deliberately not @abstractmethod, hence noqa B027).
        pass


class S3Destination(BlobStorageDestination):
    @property
    def protocol(self) -> str:
        return "s3"

    def credentials(
        self, params: dict, *, named_options: Optional[AbstractSet[str]] = None
    ) -> FileSystemCredentials:
        """Build AWS credentials, with or without a static key pair.

        A query that names no key (with ``named_options`` given) leaves the keys
        out, and dlt fills them from the AWS SDK's default chain; ``endpoint_url``
        and ``region`` apply either way.
        """
        keys = s3_static_keys(params, "S3", named_options=named_options)

        endpoint_url = params.get("endpoint_url", [None])[0]
        if endpoint_url is not None:
            parsed_endpoint = urlparse(endpoint_url)
            if not parsed_endpoint.scheme or not parsed_endpoint.netloc:
                raise ValueError("Invalid endpoint_url. Must be a valid URL.")

        credentials = AwsCredentials(
            endpoint_url=endpoint_url,
            region_name=params.get("region", [None])[0],
        )
        if keys is not None:
            credentials.aws_access_key_id, credentials.aws_secret_access_key = keys
        return credentials


class GCSDestination(BlobStorageDestination):
    @property
    def protocol(self) -> str:
        return "gs"

    def credentials(
        self, params: dict, *, named_options: Optional[AbstractSet[str]] = None
    ) -> FileSystemCredentials:
        """Builds GCS credentials from the provided parameters."""
        credentials_path = params.get("credentials_path")
        credentials_base64 = params.get("credentials_base64")
        credentials_available = any(
            map(  # noqa: C417
                lambda x: x is not None,
                [credentials_path, credentials_base64],
            )
        )
        if credentials_available is False:
            raise MissingConnectorOption(
                "credentials_path or credentials_base64", "GCS"
            )

        credentials = None
        if credentials_path:
            with open(credentials_path[0], "r") as f:
                credentials = json.load(f)
        else:
            credentials = json.loads(base64.b64decode(credentials_base64[0]).decode())  # type: ignore

        return credentials

    def dlt_dest(self, uri: str, **kwargs):
        """Build the ``BlobFS`` destination, marked to refuse default credentials.

        A query naming any option other than ``layout`` reaches ``credentials``,
        which refuses it unless it names ``credentials_path`` or
        ``credentials_base64``, so a destination built from one carries a URI
        credential. The mark is read from the query because ``config_params`` cannot
        show it: dlt drops a credential that decodes to ``null``.
        """
        dest = super().dlt_dest(uri, **kwargs)
        if any(key != "layout" for key in query_option_names(urlparse(uri).query)):
            decoded = dest.config_params.get("credentials")
            credential_type = decoded.get("type") if isinstance(decoded, dict) else None
            dest._gcs_uri_credential_type = (
                credential_type if isinstance(credential_type, str) else ""
            )
        return dest


def _gcs_has_default_credentials(credentials) -> bool:
    return (
        isinstance(credentials, CredentialsWithDefault)
        and credentials.has_default_credentials()
    )


def _gcs_uri_credential_set_aside(decoded, credentials) -> bool:
    """Tell whether dlt resolved an identity other than the URI's GCS credential.

    A service account is its ``client_email`` and an OAuth user its
    ``refresh_token``, the field gcsfs builds OAuth credentials from. dlt may fill
    other fields from its config, but the identity has to be one the decoded JSON
    sets: dlt tries the members of its GCS credentials union in order, whatever type
    the JSON has, so config fields can supply a whole identity of either member.
    """
    if _gcs_has_default_credentials(credentials):
        return True
    fields = decoded if isinstance(decoded, dict) else {}
    identity = (
        "refresh_token"
        if isinstance(credentials, GcpOAuthCredentials)
        else "client_email"
    )
    named = fields.get(identity)
    return named is None or getattr(credentials, identity, None) != named


def _gcs_refusal_detail(decoded, credentials) -> str:
    """Say why the URI's GCS credential would go unused, and what to do about it."""
    fields = decoded if isinstance(decoded, dict) else {}
    no_credential = (
        "or drop credentials_path and credentials_base64 to load with those "
        "credentials on purpose."
    )
    has_default = _gcs_has_default_credentials(credentials)
    if (
        fields.get("token") is not None
        and fields.get("refresh_token") is None
        and fields.get("client_email") is None
    ):
        return (
            "The decoded credential holds an OAuth access token and no refresh token. "
            "The GCS filesystem builds OAuth credentials from a refresh token and "
            "drops an access token, so the load would run as whatever else dlt "
            "resolves. Add refresh_token, client_id and client_secret, use a "
            f"service-account credential, {no_credential}"
        )
    if isinstance(credentials, GcpOAuthCredentials) and not has_default:
        return (
            "dlt resolved OAuth fields from its configuration in place of the "
            "credential the URI names, so it would load as that OAuth user. Put the "
            "identity in the decoded credential (client_email for a service account, "
            "refresh_token for OAuth) and remove the OAuth fields from "
            f"[destination.BlobFS.credentials], {no_credential}"
        )
    if fields.get("type") == "authorized_user" or (
        fields.get("refresh_token") is not None and fields.get("client_email") is None
    ):
        return (
            "dlt resolves an authorized_user (OAuth) credential as a service account "
            "when Google's Application Default Credentials or service-account fields "
            "in its configuration are available, and would load with those instead. "
            f"Use a service-account credential, {no_credential}"
        )
    if not has_default:
        return (
            "The decoded credential sets no client_email, so dlt would load as the "
            "service account its configuration names. Put client_email in the "
            f"decoded credential, {no_credential}"
        )
    missing = [
        field
        for field in ("client_email", "private_key")
        if getattr(credentials, field, None) is None
    ]
    lacking = f"still lacks {', '.join(missing)}" if missing else "is still incomplete"
    return (
        f"The decoded credential {lacking} after dlt's configuration, so dlt would "
        "load with Google's Application Default Credentials instead. Complete it "
        "(client_email in the decoded credential, other fields there or under "
        f"[destination.BlobFS.credentials]), {no_credential}"
    )


class AzureDestination(BlobStorageDestination):
    """Azure Blob Storage / ADLS Gen2 destination (``az://``, ``adls://``, ``abfss://``).

    The ``az://`` bucket-url scheme serves both Blob and ADLS Gen2 (they differ
    only by the account's hierarchical namespace), so ``adls://`` / ``abfss://``
    are registry aliases onto this class and the fsspec backend only ever sees
    ``az://``.
    """

    @property
    def protocol(self) -> str:
        return "az"

    def credentials(
        self, params: dict, *, named_options: Optional[AbstractSet[str]] = None
    ) -> FileSystemCredentials:
        """Build dlt Azure credentials from URI query params.

        Maps the ingestr-style short names onto dlt's spec fields; dlt's
        ``to_adlfs_credentials()`` handles the fsspec mapping downstream. Only
        supplied fields are set (dlt's spec fields default to ``None`` but are
        typed non-optional), which also narrows the parsed optionals for ``ty``.
        """
        auth = parse_azure_blob_auth(params)

        if auth.connection_string is not None:
            # dlt does not model Azure connection strings in its credential union.
            # The actual credential is forwarded through filesystem_kwargs; a
            # resolved empty object prevents dlt from probing for unrelated account
            # fields before it constructs the adlfs filesystem.
            return AzureCredentials().resolve()

        if auth.is_service_principal:
            # parse_azure_blob_auth guarantees the full triplet here; the
            # per-field `is not None` guards mirror the account-key branch and
            # narrow the parsed optionals to str for ty.
            sp_credentials = AzureServicePrincipalCredentials()
            if auth.account_name is not None:
                sp_credentials.azure_storage_account_name = auth.account_name
            if auth.tenant_id is not None:
                sp_credentials.azure_tenant_id = auth.tenant_id
            if auth.client_id is not None:
                sp_credentials.azure_client_id = auth.client_id
            if auth.client_secret is not None:
                sp_credentials.azure_client_secret = auth.client_secret
            if auth.account_host is not None:
                sp_credentials.azure_account_host = auth.account_host
            return sp_credentials

        key_credentials = AzureCredentials()
        if auth.account_name is not None:
            key_credentials.azure_storage_account_name = auth.account_name
        if auth.account_key is not None:
            key_credentials.azure_storage_account_key = auth.account_key
        if auth.sas_token is not None:
            key_credentials.azure_storage_sas_token = auth.sas_token
        if auth.account_host is not None:
            key_credentials.azure_account_host = auth.account_host
        return key_credentials

    def filesystem_kwargs(self, params: dict) -> dict:
        """Forward connection-string credentials that dlt does not model."""
        auth = parse_azure_blob_auth(params)
        if auth.connection_string is None:
            return {}
        # adlfs does not forward api_version when constructing a client from a
        # connection string, so do not pass that parsed option here.
        return {"connection_string": auth.connection_string}


#: Blob protocols whose URI query parameters dlt models as typed credentials.
#: Every other protocol reaches its fsspec backend as plain constructor arguments.
_CREDENTIAL_BUILDERS: dict[str, type[BlobStorageDestination]] = {
    "az": AzureDestination,
    "gs": GCSDestination,
    "s3": S3Destination,
}


def blob_destination_options(
    protocol: str,
    params: dict,
    *,
    named: bool = False,
    named_options: Optional[AbstractSet[str]] = None,
) -> dict:
    """Build the dlt filesystem options a blob protocol derives from URI query params.

    See ``BlobStorageDestination.destination_options``; a protocol dlt does not
    type credentials for returns no options. ``parse_qs`` has already dropped blank
    values from ``params``, so without ``named`` and ``named_options`` a query whose
    options are all blank (``access_key_id=``) reads here as an empty query and
    returns no options, and a non-empty S3 query needs both keys and has no other
    option refused by name (an ``endpoint_url`` is still checked to be a URL). A
    caller holding the raw query passes both, computed as ``dlt_dest`` does, to
    get the same behaviour as ``dlt_dest``.
    """
    builder_class = _CREDENTIAL_BUILDERS.get(protocol)
    if builder_class is None:
        return {}
    return builder_class().destination_options(
        params, named=named, named_options=named_options
    )


class BlobFSClient(dlt.destinations.impl.filesystem.filesystem.FilesystemClient):
    @property
    def dataset_path(self):
        # override to remove dataset path
        return self.bucket_path


class BlobFS(dlt.destinations.filesystem):
    #: The decoded ``type`` of a GCS credential the URI named (``""`` when it has
    #: none), set by ``GCSDestination.dlt_dest``. ``None`` leaves dlt's fallback to
    #: default credentials alone. It is an instance attribute rather than a
    #: subclass, because the class name is dlt's config section and destination type.
    _gcs_uri_credential_type: Optional[str] = None

    @property
    def client_class(self):
        return BlobFSClient

    def configuration(self, initial_config, accept_partial: bool = False):
        """Resolve the config as dlt does, then refuse a URI credential set aside.

        dlt fills the fields a GCS credential lacks from its config, and only then
        replaces an incomplete one with Application Default Credentials. It also
        resolves whichever member of its credentials union config fields complete
        first, so the config can supply a whole identity of either member. Checking
        that the resolved identity is the URI's keeps the rest of that completion and
        catches every replacement before any client exists, on every path that
        resolves through here: ``client()``, the load step and dataset access.
        """
        config = super().configuration(initial_config, accept_partial=accept_partial)
        credentials = config.credentials
        decoded = self.config_params.get("credentials")
        if self._gcs_uri_credential_type is not None and _gcs_uri_credential_set_aside(
            decoded, credentials
        ):
            raise UnusedConnectorCredential(
                "GCS", _gcs_refusal_detail(decoded, credentials)
            )
        return config
