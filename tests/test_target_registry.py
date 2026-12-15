"""Write-side registry: derivation, ambiguity rejection, and drift against the README.

`test_target_local.py` covers URI/format resolution; this file covers the registry the
resolver reads and the claims this package's README makes about it.
"""

import re
from pathlib import Path

import pytest

from dlt_filesystem.source.format.registry import FORMAT_TO_READER
from dlt_filesystem.target.registry import (
    ADVERTISED_WRITE_FORMATS,
    ADVERTISED_WRITE_FORMATS_TEXT,
    FORMAT_TO_WRITER,
    WRITE_FORMATS,
    WRITER_REGISTRATIONS,
    WriterRegistration,
    _build_writer_map,
    supported_write_format_message,
    writer_for_format,
)


def test_write_formats_is_derived_from_the_registrations():
    """The map and the tuple cannot disagree, because one is built from the other."""
    registered = tuple(
        key for registration in WRITER_REGISTRATIONS for key in registration.format_keys
    )
    assert WRITE_FORMATS == registered
    assert set(FORMAT_TO_WRITER) == set(registered)


def test_only_the_first_key_of_a_registration_is_advertised():
    """Aliases route but are not named. `yml` and `yaml` are one writer under two
    extensions, so an error that listed both would read as two formats."""
    assert ADVERTISED_WRITE_FORMATS == tuple(
        registration.format_keys[0] for registration in WRITER_REGISTRATIONS
    )
    assert ADVERTISED_WRITE_FORMATS_TEXT == ", ".join(ADVERTISED_WRITE_FORMATS)
    assert set(ADVERTISED_WRITE_FORMATS) <= set(WRITE_FORMATS)
    assert "yml" in WRITE_FORMATS and "yml" not in ADVERTISED_WRITE_FORMATS


def test_no_registered_write_alias_is_advertised():
    """The same property the read side asserts, so neither registry can drift alone.

    Non-vacuity first: with no alias registered this would pass against an
    implementation that advertised every routing key.
    """
    aliases = {
        key
        for registration in WRITER_REGISTRATIONS
        for key in registration.format_keys[1:]
    }
    assert aliases, "no registration carries an alias, so this guard proves nothing"
    assert aliases.isdisjoint(ADVERTISED_WRITE_FORMATS)
    assert aliases < set(WRITE_FORMATS), "an alias must still route"


def test_an_alias_routes_to_the_same_writer_as_its_canonical_format():
    assert writer_for_format("yml") is writer_for_format("yaml")


def test_duplicate_format_registration_is_rejected():
    """Two writers claiming one format is a bug, not a last-one-wins override."""
    with pytest.raises(ValueError, match="Duplicate file format registration: csv"):
        _build_writer_map(
            (
                WriterRegistration(lambda path, rows: None, ("csv",)),
                WriterRegistration(lambda path, rows: None, ("csv",)),
            )
        )


@pytest.mark.parametrize("file_format", WRITE_FORMATS)
def test_every_registered_format_resolves_to_a_callable(file_format):
    assert callable(writer_for_format(file_format))


def test_unregistered_format_raises():
    with pytest.raises(NotImplementedError, match="Unsupported file format: bson"):
        writer_for_format("bson")


def test_every_write_format_is_also_a_read_format():
    """A file this package writes and cannot read back is a dead end, so the write set stays
    a subset of the read set. The reverse does not hold: several formats are read-only
    on purpose (see the registration comments)."""
    assert set(WRITE_FORMATS) <= set(FORMAT_TO_READER)


def test_the_supported_format_message_names_the_advertised_set():
    message = supported_write_format_message("txt")
    assert ADVERTISED_WRITE_FORMATS_TEXT in message
    assert "(got 'txt')" in message


README = Path(__file__).resolve().parents[1] / "README.md"


def _readme_write_rows() -> list[list[str]]:
    """The format keys of every row the README's Formats table marks `Write: yes`.

    A row is identified by its Read and Write cells both holding `yes` or `no`, which
    the header and separator rows do not, rather than by the shape of the Keys cell:
    a ticked row this parser skipped is the one way the test could pass over a wrong
    table.
    """
    marks = {"yes", "no"}
    rows = []
    for line in README.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        # | Format | Keys | Read | Write | Extra |
        if len(cells) != 7 or cells[3] not in marks or cells[4] not in marks:
            continue
        if cells[4] == "yes":
            rows.append(re.findall(r"`([^`]+)`", cells[2]))
    return rows


def test_the_readme_write_column_matches_the_registry():
    """A writer registered without its README row, or a row ticked with no writer
    behind it, fails here rather than at whoever reads the table."""
    rows = _readme_write_rows()
    assert rows, "found no ticked Write cell, so the parser no longer fits the table"
    assert {keys[0] for keys in rows} == set(ADVERTISED_WRITE_FORMATS)
    # Aliases too: a row lists every key a destination may name.
    assert {key for keys in rows for key in keys} == set(WRITE_FORMATS)


def test_vortex_writer_without_the_extra_names_the_install(monkeypatch, tmp_path):
    """`vortex` stays advertised on the write side, like `yaml`, so a missing package
    has to surface as an install hint rather than a bare `ModuleNotFoundError`."""
    import sys

    from dlt_filesystem.source.error import MissingDecoderError

    for name in [m for m in sys.modules if m == "vortex" or m.startswith("vortex.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "vortex", None)
    with pytest.raises(
        MissingDecoderError, match=r"pip install 'dlt-filesystem\[vortex\]'"
    ):
        writer_for_format("vortex")(str(tmp_path / "out.vortex"), [{"id": 1}])
