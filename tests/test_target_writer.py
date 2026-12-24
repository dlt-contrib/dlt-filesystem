"""The writers themselves: what lands on disk, independent of the URI plumbing."""

import csv
import datetime
import decimal
import io
import json
import math
import os
import re
import subprocess
import sys

import pytest
import yaml

from dlt_filesystem.source.error import MissingDecoderError
from dlt_filesystem.target.registry import WRITE_FORMATS, writer_for_format

ROWS = [{"id": 1, "name": "Zoë"}, {"id": 2, "name": "Ōtautahi", "note": "late column"}]

# Writes each format from a child interpreter and reports the encoding that child's
# text handles would default to, so the parent can tell "the locale was forced" from
# "the platform ignored the request".
_CHILD = """
import sys, tempfile
from dlt_filesystem.target.registry import writer_for_format

# What `open()` in text mode would actually use, asked of a real handle rather than
# of the locale module: `locale.getencoding()` is 3.11+, and this package supports
# 3.10, where the equivalent spelling is `getpreferredencoding(False)`.
with tempfile.TemporaryFile("w") as probe:
    print(probe.encoding)

out_dir, rows = sys.argv[1], __import__("json").loads(sys.argv[2])
for file_format in sys.argv[3].split(","):
    writer_for_format(file_format)(f"{out_dir}/out.{file_format}", rows)
"""


def test_write_json_emits_one_array_document(tmp_path):
    """One document, not a concatenated stream: `read_json` parses the whole file as a
    single value and only falls back to line-delimited parsing when that fails."""
    path = tmp_path / "out.json"
    writer_for_format("json")(str(path), ROWS)

    assert json.loads(path.read_text(encoding="utf-8")) == ROWS


def test_write_json_of_no_rows_is_an_empty_array(tmp_path):
    path = tmp_path / "out.json"
    writer_for_format("json")(str(path), [])

    assert path.read_text(encoding="utf-8") == "[]"


def test_write_yaml_emits_one_sequence_document(tmp_path):
    """One document holding a list, not a `---`-separated document per row.

    Both shapes round-trip through `read_yaml`, which is why this asserts the document
    count rather than the rows: a stream would load the same records and still be a
    file no other writer here produces. Multi-row, because a single row cannot tell the
    two apart.
    """
    path = tmp_path / "out.yaml"
    writer_for_format("yaml")(str(path), ROWS)

    text = path.read_text(encoding="utf-8")
    documents = list(yaml.safe_load_all(text))
    assert len(documents) == 1
    assert documents[0] == ROWS
    assert "---" not in text


def test_write_yaml_keeps_the_column_order_of_the_row(tmp_path):
    """`sort_keys=False`, so an export reads in the order the load produced, the same
    promise `_column_union` makes for the writers that carry a header."""
    path = tmp_path / "out.yaml"
    writer_for_format("yaml")(str(path), [{"name": "Zoe", "id": 1, "age": 2}])

    assert path.read_text(encoding="utf-8").splitlines() == [
        "- name: Zoe",
        "  id: 1",
        "  age: 2",
    ]


def test_write_yaml_of_no_rows_is_an_empty_sequence(tmp_path):
    """An empty load writes an explicit empty document, not an empty file.

    Both load as zero rows here -- `_yaml_eager_decode` returns early on empty input --
    so this pins what the file *says* rather than what this reader does with it: `[]` is
    a document every YAML parser reads as an empty sequence, where an empty file is a
    parser-by-parser question.
    """
    path = tmp_path / "out.yaml"
    writer_for_format("yaml")(str(path), [])

    assert path.read_text(encoding="utf-8") == "[]\n"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == []


def test_write_yaml_spells_native_types_the_way_the_json_writers_do(tmp_path):
    """`--loader-file-format parquet` is the one path that hands a writer native values,
    and PyYAML's safe dumper raises on half of them. A `Decimal` writes as the string
    dlt's own serializer produces, keeping a scale a float would drop; the types YAML
    knows keep their native spelling, so a datetime reads back as a datetime.
    """
    path = tmp_path / "out.yaml"
    writer_for_format("yaml")(
        str(path),
        [
            {
                "price": decimal.Decimal("1.50"),
                "at": datetime.time(9, 30),
                "blob": b"hi",
                "ts": datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc),
            }
        ],
    )

    text = path.read_text(encoding="utf-8")
    assert "!!binary" in text, "bytes keep YAML's own binary tag rather than a repr"

    # Read with PyYAML, so these are claims about the file. Through omniload's own
    # reader the `!!binary` becomes the base64 string `'aGk='`, which is what `.json`
    # and `.jsonl` round-trip the same value to, by a different on-disk spelling.
    loaded = yaml.safe_load(text)[0]
    # dlt's spelling for the two types PyYAML would refuse, so a decimal keeps a scale
    # a float would drop and a time keeps its ISO form.
    assert loaded["price"] == "1.50"
    assert loaded["at"] == "09:30:00"
    # ... and the two it does know keep their native YAML types, so a datetime reads
    # back as a datetime rather than as text.
    assert loaded["ts"] == datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    assert loaded["blob"] == b"hi"


def test_write_msgpack_emits_one_map_per_row_back_to_back(tmp_path):
    """A stream of maps, the shape `msgpack.Packer` emits and the reader streams, not
    one array holding them, which would unpack as a single list."""
    msgpack = pytest.importorskip("msgpack")
    path = tmp_path / "out.msgpack"
    writer_for_format("msgpack")(str(path), ROWS)

    assert list(msgpack.Unpacker(io.BytesIO(path.read_bytes()))) == ROWS


def test_write_yaml_without_pyyaml_names_the_install(tmp_path, monkeypatch):
    """The same install hint the reader gives, rather than a bare ImportError.

    PyYAML is an unconditional `dlt` dependency, so this branch is unreachable through
    a real install; it exists so the writer keeps the contract omniload's YAML page
    states for the format as a whole: https://omniload.readthedocs.io/connect/format/yaml.html
    """
    monkeypatch.setitem(sys.modules, "yaml", None)

    with pytest.raises(MissingDecoderError) as exc:
        writer_for_format("yaml")(str(tmp_path / "out.yaml"), ROWS)

    assert "dlt-filesystem[iterable]" in str(exc.value)


def test_writers_emit_utf8_whatever_the_locale(tmp_path):
    """The readers decode as UTF-8 unconditionally (`json.loadb` accepts nothing else,
    Polars defaults to it), so a locale-encoded export would not read back on the
    machine that wrote it. A text handle's encoding is fixed at interpreter startup, so
    forcing a non-UTF-8 default needs a child process rather than a monkeypatch.
    """
    # XLSX is a zip container, so it has no text encoding to get wrong at this level.
    binary_formats = {
        "arrow",
        "avro",
        "cbor",
        "feather",
        "ipc",
        "msgpack",
        "orc",
        "parquet",
        "vortex",
        "xlsx",
    }
    text_formats = [f for f in WRITE_FORMATS if f not in binary_formats]
    child = subprocess.run(  # noqa: S603  # trusted: sys.executable + a fixed code string
        [
            sys.executable,
            "-c",
            _CHILD,
            str(tmp_path),
            json.dumps(ROWS),
            ",".join(text_formats),
        ],
        env={
            **os.environ,
            "LC_ALL": "C",
            "PYTHONUTF8": "0",
            "PYTHONCOERCECLOCALE": "0",
        },
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stderr
    if child.stdout.strip().lower().replace("-", "") in {"utf8", "cp65001"}:
        pytest.skip(f"platform kept a UTF-8 default: {child.stdout.strip()}")

    for file_format in text_formats:
        written = (tmp_path / f"out.{file_format}").read_bytes().decode("utf-8")
        assert "Zoë" in written and "Ōtautahi" in written, file_format


# --- the columnar writers, on Polars (#328) ---

# One row past Polars' default inference window, which is 100 rows.
PAST_THE_WINDOW = [{"id": i} for i in range(150)] + [{"id": 150, "late": "x"}]


def test_write_csv_keeps_a_column_that_first_appears_past_the_inference_window(
    tmp_path,
):
    """dlt omits null keys per row, so a column can first appear anywhere in a load.

    Polars infers a schema from the first 100 rows unless told otherwise, and this
    fixture puts the only row carrying `late` well past that, so a default-window
    inference drops the column from the header rather than failing.
    """
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), PAST_THE_WINDOW)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id,late"
    assert lines[-1] == "150,x"


def test_write_parquet_keeps_a_column_that_first_appears_past_the_inference_window(
    tmp_path,
):
    """The same window, for the writer whose schema is the file's own."""
    import pyarrow.parquet as pq

    path = tmp_path / "out.parquet"
    writer_for_format("parquet")(str(path), PAST_THE_WINDOW)

    table = pq.read_table(path)
    assert table.column_names == ["id", "late"]
    assert table.to_pylist()[-1] == {"id": 150, "late": "x"}


def test_write_csv_keeps_crlf_line_endings(tmp_path):
    """What this destination has always written -- `csv.DictWriter` defaults to CRLF,
    as does RFC 4180 -- where Polars defaults to LF. Asserted on the bytes, because a
    text-mode read translates the ending away and would pass either way."""
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), ROWS)

    written = path.read_bytes()
    assert written.startswith(b"id,name,note\r\n")
    assert written.endswith(b"\r\n")
    assert b"\n" not in written.replace(b"\r\n", b"")


def test_write_csv_writes_a_nested_value_as_json(tmp_path):
    """A nested document reaches a CSV export from any JSON-shaped source, and Polars
    refuses a struct or list column outright. It is encoded rather than left to abort,
    and as JSON rather than as the `str()` of a Python object: the replaced writer wrote
    `{'a': 1}`, which is valid neither as JSON nor as anything a reader parses.
    """
    path = tmp_path / "out.csv"
    writer_for_format("csv")(
        str(path), [{"id": 1, "meta": {"a": 1, "b": "x"}, "tags": ["p", "q"]}]
    )

    row = next(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert json.loads(row["meta"]) == {"a": 1, "b": "x"}
    assert json.loads(row["tags"]) == ["p", "q"]


def test_write_csv_spells_bytes_the_way_the_json_writers_do(tmp_path):
    """`--loader-file-format parquet` hands a writer native `bytes`, and CSV has no
    column type for them. The replaced writer wrote the Python repr `b'hi'`; this
    writes the base64 string `.jsonl` writes for the same value, so one column reads
    the same whichever format the export names.
    """
    rows = [{"blob": b"hi"}]
    csv_path, jsonl_path = tmp_path / "out.csv", tmp_path / "out.jsonl"
    writer_for_format("csv")(str(csv_path), rows)
    writer_for_format("jsonl")(str(jsonl_path), rows)

    cell = next(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
    assert cell["blob"] == json.loads(jsonl_path.read_text(encoding="utf-8"))["blob"]
    assert cell["blob"] == "aGk="


def test_write_parquet_keeps_snappy_compression(tmp_path):
    """PyArrow's default and this destination's output to date. Polars defaults to
    Zstd, which is smaller but is a codec a consumer either supports or fails on, so
    the migration pins the one already being written."""
    import pyarrow.parquet as pq

    path = tmp_path / "out.parquet"
    writer_for_format("parquet")(str(path), ROWS)

    metadata = pq.ParquetFile(path).metadata
    codecs = {
        metadata.row_group(group).column(column).compression
        for group in range(metadata.num_row_groups)
        for column in range(metadata.num_columns)
    }
    assert codecs == {"SNAPPY"}


# Each builds an Arrow table that ORC has no type for, so PyArrow refuses it only once
# the ORC write starts, not while the table is built. `time64[us]` is the type a
# Parquet staging file hands back for a time of day.
ORC_REFUSES = {
    "time64": [{"t": datetime.time(1, 2, 3)}],
    "null": [{"t": None}],
}


@pytest.mark.parametrize("arrow_type", ORC_REFUSES)
def test_write_orc_refusing_a_type_leaves_no_file(tmp_path, arrow_type):
    """An empty file at the path reads as an export that ran, and ORC readers then
    refuse it as too small to be ORC."""
    import pyarrow as pa

    path = tmp_path / "out.orc"
    with pytest.raises(pa.ArrowNotImplementedError, match=f"type: {arrow_type}"):
        writer_for_format("orc")(str(path), ORC_REFUSES[arrow_type])

    assert not path.exists()


@pytest.mark.parametrize("arrow_type", ORC_REFUSES)
def test_write_orc_refusing_a_type_keeps_the_file_already_there(tmp_path, arrow_type):
    """A refused export over an earlier one leaves the earlier one as it was, rather
    than truncated to nothing."""
    import pyarrow as pa

    path = tmp_path / "out.orc"
    writer_for_format("orc")(str(path), ROWS)
    before = path.read_bytes()

    with pytest.raises(pa.ArrowNotImplementedError, match=f"type: {arrow_type}"):
        writer_for_format("orc")(str(path), ORC_REFUSES[arrow_type])

    assert path.read_bytes() == before


def test_write_csv_of_no_rows_writes_the_header_line_it_always_has(tmp_path):
    """An empty load writes one empty line, which is what `csv.DictWriter` produced for
    a header of no columns. Asserted on the bytes because both an empty file and this
    one read back as zero rows, so the end-to-end case cannot tell them apart."""
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), [])

    assert path.read_bytes() == b"\r\n"


def test_write_csv_keeps_float_values_through_a_spelling_change(tmp_path):
    """Polars spells some floats differently from `str()`: `1e-05` writes as `0.00001`,
    `1e-07` as `1e-7`, and a NaN as `NaN`. The spelling is cosmetic and the value is
    not, so this pins the values rather than the text a Polars release chooses.
    """
    values = [1e-5, 1e-7, 1e20, 1e308, 5e-324, 0.1, -0.0, float("inf")]
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), [{"a": value} for value in values])

    read_back = [
        float(row["a"])
        for row in csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    ]
    assert read_back == values
    # `-0.0 == 0.0`, so the sign is asserted rather than left to the comparison above.
    assert math.copysign(1, read_back[values.index(-0.0)]) == -1
    # NaN compares unequal to itself, so it is asserted separately rather than left out.
    nan_path = tmp_path / "nan.csv"
    writer_for_format("csv")(str(nan_path), [{"a": float("nan")}])
    assert math.isnan(
        float(
            next(csv.DictReader(nan_path.read_text(encoding="utf-8").splitlines()))["a"]
        )
    )


def test_write_csv_spells_a_nested_value_before_polars_types_the_column(tmp_path):
    """Polars types a column across the whole load, so spelling a nested value read back
    out of a frame would not spell the value dlt produced.

    Two rows carrying different keys come back with each other's keys as null; a list of
    one integer past f64's exact range, beside a list of one float, comes back rounded.
    dlt keeps a nested column as a single JSON column rather than splitting it into
    variants, so both are reachable on the default load path.
    """
    path = tmp_path / "out.csv"
    writer_for_format("csv")(
        str(path),
        [
            {"meta": {"a": 1}, "tags": [9007199254740993]},
            {"meta": {"b": 2}, "tags": [0.5]},
        ],
    )

    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert [json.loads(row["meta"]) for row in rows] == [{"a": 1}, {"b": 2}]
    assert [json.loads(row["tags"]) for row in rows] == [[9007199254740993], [0.5]]


def test_write_csv_spells_a_list_of_several_types(tmp_path):
    """The third way a typed column changes a nested value: Polars cannot build a series
    from a list holding a string, an integer and a boolean at all, so a row dlt happily
    produces would abort the export rather than lose precision quietly."""
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), [{"tags": ["p", 1, True]}])

    row = next(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    tags = json.loads(row["tags"])
    assert tags == ["p", 1, True]
    # `True == 1` in Python, so the values alone do not say the boolean stayed one.
    assert [type(tag) for tag in tags] == [str, int, bool]


def test_write_csv_keeps_a_record_whose_only_column_is_null(tmp_path):
    """A record with every field null is a blank line in a one-column file, and a blank
    line is not a record to most readers, so the row is lost on the way back in. The csv
    module wrote a quoted empty field here; Polars leaves a null bare, so the file is
    written quoted. dlt omits a null key rather than writing it, which is what makes a
    one-column load produce an empty record in the first place.

    Quoted rather than filled: filling the null would mean casting the column to text,
    and a date or a float is spelled differently by a cast than by the CSV writer, so
    the one file that happened to carry a null would read differently from every other.
    """
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), [{"name": "a"}, {}, {"name": "b"}])

    assert path.read_bytes() == b'"name"\r\n"a"\r\n""\r\n"b"\r\n'
    assert len(list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))) == 3


def test_write_csv_of_rows_that_carry_no_columns_at_all(tmp_path):
    """Every row null across a one-column load leaves rows with no keys, and Polars
    refuses a frame with height and no width. The file says zero rows, which is what the
    replaced writer's blank lines also read back as."""
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), [{}, {}])

    assert path.read_bytes() == b"\r\n"


def test_write_csv_writes_a_decimal_wider_than_polars_holds(tmp_path):
    """Polars stops at 128-bit decimals where PyArrow reached for a 256-bit one, so a
    `DECIMAL(50,2)` column that the replaced writer exported would abort this one. A
    decimal is spelled by dlt's serializer for that reason, which keeps every digit and
    leaves an ordinary decimal reading exactly as it did."""
    path = tmp_path / "out.csv"
    wide = decimal.Decimal("1234567890123456789012345678901234567890.12")
    writer_for_format("csv")(
        str(path), [{"wide": wide, "ordinary": decimal.Decimal("1.50")}]
    )

    row = next(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert decimal.Decimal(row["wide"]) == wide
    assert row["ordinary"] == "1.50"


def test_write_csv_keeps_native_spelling_in_a_one_column_file_with_a_null(tmp_path):
    """The quoting above must not reach the values themselves: a datetime is spelled by
    the CSV writer either way, not by a cast to text, so a file that carries a null
    reads the same as one that does not."""
    when = datetime.datetime(2020, 1, 1, 12, 0)
    with_null = tmp_path / "with_null.csv"
    without_null = tmp_path / "without_null.csv"
    writer_for_format("csv")(str(with_null), [{"at": when}, {}])
    writer_for_format("csv")(str(without_null), [{"at": when}])

    written = with_null.read_text(encoding="utf-8")
    assert "2020-01-01T12:00:00.000000" in written
    assert (
        next(csv.DictReader(written.splitlines()))["at"]
        == next(csv.DictReader(without_null.read_text(encoding="utf-8").splitlines()))[
            "at"
        ]
    )


# Loads whose numbers Polars would write rounded, and which PyArrow refused outright.
# dlt splits a scalar column of two types into variants but keeps a nested one whole,
# so a list or a struct field is how this arrives in practice.
ROUNDED_BY_A_DOUBLE = {
    "a bare column": [{"v": 9007199254740993}, {"v": 0.5}],
    "a list": [{"v": [9007199254740993]}, {"v": [0.5]}],
    "one struct field": [{"v": {"n": 9007199254740993}}, {"v": {"n": 0.5}}],
    # Widened to lists of floats within the first row, then to lists of strings by the
    # second, so the column's final type says nothing about the rounding on the way.
    "a list widened twice": [{"v": [[9007199254740993], [0.5]]}, {"v": [["s"]]}],
    # A Decimal is a number a double cannot hold either, and it is not an int.
    "a decimal": [{"v": decimal.Decimal("9007199254740993")}, {"v": 0.5}],
}


@pytest.mark.parametrize("rows", ROUNDED_BY_A_DOUBLE.values(), ids=ROUNDED_BY_A_DOUBLE)
def test_writers_refuse_to_round_a_number_a_double_cannot_hold(tmp_path, rows):
    """PyArrow refused a column holding both a large number and a float, rather than
    widening it and writing the number rounded. Polars widens silently, so the values
    are compared against the frame before it is written."""
    with pytest.raises(ValueError, match="'v'"):
        writer_for_format("parquet")(str(tmp_path / "out.parquet"), rows)


# The same shapes, where nothing is rounded. A check that reads the column as a whole
# rather than value by value refuses these too, which would be worse than the bug.
EXACT_ALONGSIDE_A_FLOAT = {
    "separate struct fields": [{"v": {"n": 9007199254740993, "ratio": 0.5}}],
    "separate list entries": [{"v": [{"n": 9007199254740993}, {"ratio": 0.5}]}],
    "a large integer alone": [{"v": 9007199254740993}, {"v": 1}],
    "a float column with no large number": [{"v": 0.1}, {"v": 0.5}],
    "a large integer beside text": [{"v": 9007199254740993}, {"v": "x"}],
    # The same double widening as the refused case above, with the float in its own
    # row: Polars goes straight to text and writes every digit, so nothing is rounded
    # and the check has to tell the two apart by the values, not by the type.
    "a list widened twice, exactly": [
        {"v": [[9007199254740993]]},
        {"v": [[0.5]]},
        {"v": [["s"]]},
    ],
}


@pytest.mark.parametrize(
    "rows", EXACT_ALONGSIDE_A_FLOAT.values(), ids=EXACT_ALONGSIDE_A_FLOAT
)
def test_the_rounding_check_leaves_an_exact_load_alone(tmp_path, rows):
    """Every value here survives as itself, so the write goes through."""
    import pyarrow.parquet as pq

    path = tmp_path / "out.parquet"
    writer_for_format("parquet")(str(path), rows)

    assert len(pq.read_table(path).to_pylist()) == len(rows)


def test_the_rounding_check_writes_a_large_integer_as_itself(tmp_path):
    """The check is about the widening, not about the size: a large integer in a column
    with no float in it is exact as an int64 and reads back digit for digit."""
    import pyarrow.parquet as pq

    path = tmp_path / "out.parquet"
    writer_for_format("parquet")(str(path), [{"id": 9007199254740993}, {"id": 1}])

    assert pq.read_table(path).to_pylist() == [{"id": 9007199254740993}, {"id": 1}]


@pytest.mark.parametrize("number", [2**64, -(2**63) - 1], ids=["above", "below"])
def test_a_number_past_64_bits_is_pointed_at_cbor_and_yaml_alone(tmp_path, number):
    """dlt's default JSON backend (meteorjson from dlt 1.34, orjson before) raises past
    64 bits and MessagePack has no encoding for them, so a refusal naming either would
    send the operator to a destination that fails the same load. The first value past
    each end."""
    with pytest.raises(ValueError) as excinfo:
        writer_for_format("parquet")(
            str(tmp_path / "out.parquet"), [{"v": [number]}, {"v": [0.5]}]
        )

    message = str(excinfo.value)
    assert "CBOR" in message and "YAML" in message
    assert "JSON" not in message and "MessagePack" not in message


@pytest.mark.parametrize(
    "number",
    [2**53 + 1, 2**64 - 1, -(2**63)],
    ids=["past a double", "the top", "the bottom"],
)
def test_a_number_inside_64_bits_is_still_pointed_at_json(tmp_path, number):
    """The band JSON does keep, which is where a rounded number usually sits, up to
    and including both ends of it. Every destination that keeps it is named."""
    with pytest.raises(ValueError) as excinfo:
        writer_for_format("parquet")(
            str(tmp_path / "out.parquet"), [{"v": [number]}, {"v": [0.5]}]
        )

    for name in ("CBOR", "JSON", "JSONL", "MessagePack", "YAML"):
        assert re.search(rf"\b{name}\b", str(excinfo.value)), name


# Loads Polars would write with a number missing. A column holding an integer from
# 2**127 up beside any other integer is typed `Int128`, which stops one short of it,
# and Polars nulls the value rather than raising, even with `strict=True`.
NULLED_BY_POLARS = {
    "beside a negative": [{"v": -1}, {"v": 2**127}],
    "beside a positive": [{"v": 1}, {"v": 2**127}],
    "ahead of the integer beside it": [{"v": 2**127}, {"v": 1}],
    "at the top of the unsigned 128-bit range": [{"v": 1}, {"v": 2**128 - 1}],
    "beside an integer past 64 bits": [{"v": 2**64}, {"v": 2**127}],
}


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
@pytest.mark.parametrize("rows", NULLED_BY_POLARS.values(), ids=NULLED_BY_POLARS)
def test_writers_refuse_a_number_polars_would_write_as_null(
    tmp_path, file_format, rows
):
    """The export used to finish with an empty field where the number was. Refused by
    column and by value, and before the path is opened, so nothing is left behind."""
    path = tmp_path / f"out.{file_format}"

    with pytest.raises(ValueError, match="'v'") as excinfo:
        writer_for_format(file_format)(str(path), rows)

    lost = next(row["v"] for row in rows if row["v"] >= 2**127)
    assert str(lost) in str(excinfo.value), "names the value"
    assert "YAML" in str(excinfo.value)
    assert "CBOR" in str(excinfo.value)
    assert not path.exists()


# The nested forms. Only Parquet reaches the frame with these: CSV spells a nested
# value through dlt's JSON first, which raises on an integer past 64 bits itself.
NULLED_INSIDE_A_NESTED_VALUE = {
    "one struct field": [{"v": {"n": 1}}, {"v": {"n": 2**127}}],
    "a struct inside a list": [{"v": [{"n": 1}]}, {"v": [{"n": 2**127}]}],
    # Infers `List(Int128)`, which the `UInt64` narrowing would cast the null through.
    "a bare list": [{"v": [1]}, {"v": [2**127]}],
}


@pytest.mark.parametrize(
    "rows", NULLED_INSIDE_A_NESTED_VALUE.values(), ids=NULLED_INSIDE_A_NESTED_VALUE
)
def test_parquet_refuses_a_nested_number_polars_would_write_as_null(tmp_path, rows):
    """A struct field or a list element is typed exactly as a column is, so it is
    nulled the same way."""
    with pytest.raises(ValueError, match=str(2**127)):
        writer_for_format("parquet")(str(tmp_path / "out.parquet"), rows)


# The neighbours of that band, which a 128-bit column does hold, and a null, which the
# check must not read as a lost number. CSV writes every one of them as itself.
HELD_BY_A_128_BIT_COLUMN = {
    "2**63 beside a negative": [{"v": -1}, {"v": 2**63}],
    "2**64 beside a negative": [{"v": -1}, {"v": 2**64}],
    "the largest signed 128-bit integer": [{"v": -1}, {"v": 2**127 - 1}],
    "the smallest signed 128-bit integer": [{"v": 1}, {"v": -(2**127)}],
    "below the signed 64-bit range": [{"v": 1}, {"v": -(2**63) - 1}],
    "2**127 alone": [{"v": 2**127}],
    "2**127 beside a null": [{"v": 2**127}, {"v": None}],
}


@pytest.mark.parametrize(
    "rows", HELD_BY_A_128_BIT_COLUMN.values(), ids=HELD_BY_A_128_BIT_COLUMN
)
def test_csv_writes_an_integer_a_128_bit_column_holds(tmp_path, rows):
    """Every value here survives the frame, so the write goes through digit for
    digit."""
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), rows)

    written = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert [int(row["v"]) if row["v"] else None for row in written] == [
        row["v"] for row in rows
    ]


def test_csv_writes_the_same_load_exactly_because_it_spells_first(tmp_path):
    """CSV spells a nested value before Polars types the column, so the load the
    Parquet writer refuses is written exactly rather than refused."""
    path = tmp_path / "out.csv"
    writer_for_format("csv")(str(path), [{"tags": [9007199254740993]}, {"tags": [0.5]}])

    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert [json.loads(row["tags"]) for row in rows] == [[9007199254740993], [0.5]]


# A decimal column Polars would write with a number missing. It types the column at the
# largest scale among the values with 38 digits in all, and nulls a value with more
# whole digits than that leaves room for, rather than raising. `TINY` has 34 decimal
# places, so the column holds up to four whole digits.
TINY = decimal.Decimal("0." + "1234567890" * 3 + "1234")
FINEST = decimal.Decimal("0." + "1234567890" * 3 + "12345")
NULLED_DECIMALS = {
    "a whole decimal beside 35 places": [
        {"v": decimal.Decimal(10**10)},
        {"v": FINEST},
    ],
    "the same, finest first": [{"v": FINEST}, {"v": decimal.Decimal(10**10)}],
    "the first value past the room left": [
        {"v": decimal.Decimal(10_000)},
        {"v": TINY},
    ],
    "the same, negative": [{"v": decimal.Decimal(-10_000)}, {"v": TINY}],
    # dlt splits an int and a decimal into variant columns, but a caller of the writer
    # can pass both in one.
    "an integer beside a decimal": [{"v": 10**10}, {"v": FINEST}],
    "one struct field": [
        {"v": {"n": decimal.Decimal(10_000)}},
        {"v": {"n": TINY}},
    ],
    "a struct inside a list": [
        {"v": [{"n": decimal.Decimal(10_000)}]},
        {"v": [{"n": TINY}]},
    ],
    "a bare list": [{"v": [decimal.Decimal(10_000), TINY]}],
    # The null is made within the first row, then a list of strings widens the column
    # away from decimal altogether, so nothing in its final type says a number was lost.
    "a list widened to text": [
        {"v": [decimal.Decimal(10_000), TINY]},
        {"v": ["s"]},
    ],
}


@pytest.mark.parametrize("rows", NULLED_DECIMALS.values(), ids=NULLED_DECIMALS)
def test_parquet_refuses_a_decimal_polars_would_write_as_null(tmp_path, rows):
    """The export used to finish with an empty field where the number was. dlt stages a
    decimal column whose type changes mid-load as one file per type, and the
    destination reads them back as one load, so this is reachable from a pipeline.
    Refused by column and by value, before the path is opened."""
    path = tmp_path / "out.parquet"

    with pytest.raises(ValueError, match="'v'") as excinfo:
        writer_for_format("parquet")(str(path), rows)

    assert "would write as a null" in str(excinfo.value)
    assert not path.exists()


def test_the_decimal_refusal_names_the_value(tmp_path):
    with pytest.raises(ValueError, match="number -10000,"):
        writer_for_format("parquet")(
            str(tmp_path / "out.parquet"),
            [{"v": decimal.Decimal(-10_000)}, {"v": TINY}],
        )


# The neighbours, which the column does hold, and loads where only an unrelated column
# opens the check. Each is written as itself.
HELD_DECIMALS = {
    "the last value with room": [{"v": decimal.Decimal(9_999)}, {"v": TINY}],
    "the same, negative": [{"v": decimal.Decimal(-9_999)}, {"v": TINY}],
    "one scale throughout": [
        {"v": decimal.Decimal("10000000000.5")},
        {"v": decimal.Decimal("0.25")},
    ],
    "a wide decimal alone": [{"v": decimal.Decimal(10**30)}],
    "a decimal beside a null": [{"v": FINEST}, {"v": None}],
    "a small value at 37 places": [
        {"v": decimal.Decimal(5)},
        {"v": decimal.Decimal("0." + "1" * 37)},
    ],
    # The whole-load check opens on the unrelated number and finds nothing lost.
    "a fine decimal beside an unrelated larger number": [
        {"v": TINY, "n": 10**10, "flag": True},
        {"v": TINY, "n": 1, "flag": False},
    ],
}


@pytest.mark.parametrize("rows", HELD_DECIMALS.values(), ids=HELD_DECIMALS)
def test_parquet_writes_a_decimal_the_column_holds(tmp_path, rows):
    import pyarrow.parquet as pq

    path = tmp_path / "out.parquet"
    writer_for_format("parquet")(str(path), rows)

    assert pq.read_table(path).to_pylist() == [
        {key: row.get(key) for key in rows[0]} for row in rows
    ]


@pytest.mark.parametrize("case", ["the last value with room", "the same, negative"])
def test_the_decimal_gate_stays_shut_where_the_column_holds_every_value(
    tmp_path, monkeypatch, case
):
    """The check opens only where a value can be lost, so a decimal load whose values
    all fit is written without it. A gate one digit too eager writes the same file,
    which nothing else here would notice."""
    import dlt_filesystem.target.writer as writer

    def ran(*_args):
        raise AssertionError("the positional check ran")

    monkeypatch.setattr(writer, "_refuse_a_rounded_number", ran)
    writer_for_format("parquet")(str(tmp_path / "out.parquet"), HELD_DECIMALS[case])
