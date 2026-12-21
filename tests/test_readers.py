"""Tests for reading both official label sources and the pixel path."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from ferplus_prep.constants import VOTE_COLUMNS
from ferplus_prep.errors import AnnotationParseError, ImageDecodeError
from ferplus_prep.labels import (
    LabelSourceReport,
    Votes,
    read_fer2013_labels,
    read_fer2013_rows,
    read_ferplus_csv,
    read_official_label_csv,
    unique_name_coverage,
)
from ferplus_prep.pipeline import parse_pixel_blob

from conftest import gray_blob, write_fer2013, write_ferplus, write_official_labels


# --------------------------------------------------------------------------- #
# fer2013.csv
# --------------------------------------------------------------------------- #


def test_read_fer2013_rows_preserves_order(tmp_path: Path) -> None:
    path = write_fer2013(tmp_path / "fer2013.csv", [(3, gray_blob(1)), (4, gray_blob(2))])
    rows = read_fer2013_rows(path)
    assert len(rows) == 2
    assert rows[0][0] == 3
    assert rows[1][0] == 4
    assert rows[0][2] in {"Training", "PublicTest", "PrivateTest"}


def test_read_fer2013_rows_rejects_a_foreign_header(tmp_path: Path) -> None:
    path = tmp_path / "wrong.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(AnnotationParseError):
        read_fer2013_rows(path)


def test_read_fer2013_rows_rejects_wrong_column_count(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("emotion,pixels,Usage\n0,1 2 3\n", encoding="utf-8")
    with pytest.raises(AnnotationParseError):
        read_fer2013_rows(path)


def test_read_fer2013_labels_indexes_by_position(tmp_path: Path) -> None:
    path = write_fer2013(tmp_path / "fer2013.csv", [(5, gray_blob()), (6, gray_blob())])
    labels = read_fer2013_labels(path)
    assert labels == {0: 5, 1: 6}


# --------------------------------------------------------------------------- #
# Pixels
# --------------------------------------------------------------------------- #


def test_parse_pixel_blob_roundtrips_exactly() -> None:
    values = [i % 256 for i in range(48 * 48)]
    data = parse_pixel_blob(" ".join(str(v) for v in values), where="test")
    assert list(data) == values


def test_parse_pixel_blob_rejects_short_input() -> None:
    with pytest.raises(ImageDecodeError):
        parse_pixel_blob(" ".join(["0"] * 100), where="test")


def test_parse_pixel_blob_rejects_out_of_range() -> None:
    with pytest.raises(ImageDecodeError):
        parse_pixel_blob(" ".join(["300"] * (48 * 48)), where="test")


def test_parse_pixel_blob_distinguishes_out_of_range_from_non_integer() -> None:
    """Regression: both used to be reported as "non-integer pixel value".

    ``bytes()`` raises ``ValueError`` for a value above 255 and for a non-numeric
    token alike, so the original code called a clipped pixel a syntax error. The
    messages must name the actual defect.
    """
    with pytest.raises(ImageDecodeError, match="outside 0..255"):
        parse_pixel_blob(" ".join(["256"] * (48 * 48)), where="test")
    with pytest.raises(ImageDecodeError, match="not an integer"):
        parse_pixel_blob(" ".join(["abc"] * (48 * 48)), where="test")


def test_parse_pixel_blob_accepts_the_full_byte_range() -> None:
    blob = " ".join(str(v) for v in (0, 255) * (48 * 48 // 2))
    data = parse_pixel_blob(blob, where="test")
    assert data[0] == 0 and data[1] == 255


def test_parse_pixel_blob_tolerates_variable_whitespace() -> None:
    blob = "   ".join(["7"] * (48 * 48))
    data = parse_pixel_blob(blob, where="test")
    assert set(data) == {7}


# --------------------------------------------------------------------------- #
# fer2013new.csv
# --------------------------------------------------------------------------- #


def test_read_ferplus_csv_keeps_every_row(tmp_path: Path) -> None:
    rows = [
        ("Training", "fer0000000.png", [0] * 10),
        ("Training", "", [0] * 9 + [10]),
    ]
    path = write_ferplus(tmp_path / "fer2013new.csv", rows)
    report = LabelSourceReport()
    parsed = read_ferplus_csv(path, report=report)
    assert len(parsed) == 2
    assert report.blank_names == 1
    assert parsed[1][1] == ""


def test_read_ferplus_csv_records_duplicate_names(tmp_path: Path) -> None:
    rows = [
        ("Training", "fer0000000.png", [10] + [0] * 9),
        ("Training", "fer0000000.png", [0] * 5 + [5] + [0] * 4),
    ]
    path = write_ferplus(tmp_path / "fer2013new.csv", rows)
    report = LabelSourceReport()
    read_ferplus_csv(path, report=report)
    assert report.duplicate_names == {"fer0000000.png": 2}


def test_read_ferplus_csv_flags_vote_sum_anomaly(tmp_path: Path) -> None:
    rows = [("Training", "fer0000000.png", [4, 0, 0, 0, 3, 1, 0, 0, 1, 0])]  # sums to 9
    path = write_ferplus(tmp_path / "fer2013new.csv", rows)
    report = LabelSourceReport()
    read_ferplus_csv(path, report=report)
    assert len(report.vote_sum_anomalies) == 1


def test_read_ferplus_csv_counts_name_offset_rows(tmp_path: Path) -> None:
    """A name whose number is not its row index must be counted as an offset."""
    rows = [
        ("Training", "fer0000000.png", [10] + [0] * 9),
        ("Training", "fer0000009.png", [10] + [0] * 9),  # should have been fer0000001
    ]
    path = write_ferplus(tmp_path / "fer2013new.csv", rows)
    report = LabelSourceReport()
    read_ferplus_csv(path, report=report)
    assert report.name_offset_rows == 1


def test_read_ferplus_csv_accepts_the_original_header_without_names(tmp_path: Path) -> None:
    path = tmp_path / "old.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Usage", *VOTE_COLUMNS])
        writer.writerow(["Training", *([10] + [0] * 9)])
    rows = read_ferplus_csv(path)
    assert len(rows) == 1
    assert rows[0][1] == ""


def test_read_ferplus_csv_rejects_a_shifted_header(tmp_path: Path) -> None:
    """A header with the vote columns rotated must not be accepted silently."""
    path = tmp_path / "shifted.csv"
    columns = list(VOTE_COLUMNS)
    columns[0], columns[1] = columns[1], columns[0]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Usage", "Image name", *columns])
        writer.writerow(["Training", "fer0000000.png", *([10] + [0] * 9)])
    with pytest.raises(AnnotationParseError):
        read_ferplus_csv(path)


def test_read_ferplus_csv_skips_malformed_rows_into_the_report(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Usage", "Image name", *VOTE_COLUMNS])
        writer.writerow(["Training", "fer0000000.png", *([10] + [0] * 9)])
        writer.writerow(["Training", "fer0000001.png"])  # truncated
    report = LabelSourceReport()
    rows = read_ferplus_csv(path, report=report)
    assert len(rows) == 1
    assert report.parse_errors


def test_unique_name_coverage(tmp_path: Path) -> None:
    rows = [
        ("Training", "fer0000000.png", [10] + [0] * 9),
        ("Training", "fer0000000.png", [10] + [0] * 9),
        ("Training", "", [0] * 9 + [10]),
    ]
    path = write_ferplus(tmp_path / "fer2013new.csv", rows)
    parsed = read_ferplus_csv(path)
    unique, named = unique_name_coverage(parsed)
    assert unique == 1
    assert named == 2


# --------------------------------------------------------------------------- #
# data/FER2013*/label.csv
# --------------------------------------------------------------------------- #


def test_read_official_label_csv_parses_name_bbox_votes(tmp_path: Path) -> None:
    root = write_official_labels(
        tmp_path / "labels",
        {"FER2013Train": [("fer0000000.png", [10] + [0] * 9)]},
    )
    rows = read_official_label_csv([root / "FER2013Train" / "label.csv"])
    assert len(rows) == 1
    name, bbox, votes = rows[0]
    assert name == "fer0000000.png"
    assert bbox == "(0, 0, 48, 48)"
    assert votes.counts[0] == 10


def test_read_official_label_csv_does_not_drop_rows_on_field_count(tmp_path: Path) -> None:
    """Regression: the reader once required 3+10 fields and dropped every row."""
    root = write_official_labels(
        tmp_path / "labels",
        {"FER2013Train": [("fer0000000.png", [10] + [0] * 9)]},
    )
    report = LabelSourceReport()
    rows = read_official_label_csv([root / "FER2013Train" / "label.csv"], report=report)
    assert len(rows) == 1
    assert report.parse_errors == []


def test_read_official_label_csv_reports_short_rows(tmp_path: Path) -> None:
    path = tmp_path / "label.csv"
    path.write_text("fer0000000.png,(0, 0, 48, 48),1,2\n", encoding="utf-8")
    report = LabelSourceReport()
    rows = read_official_label_csv([path], report=report)
    assert rows == []
    assert report.parse_errors


# --------------------------------------------------------------------------- #
# Votes value object
# --------------------------------------------------------------------------- #


def test_votes_as_dict_uses_header_names() -> None:
    votes = Votes(tuple([1, 2, 3, 4, 0, 0, 0, 0, 0, 0]))
    mapping = votes.as_dict()
    assert mapping["neutral"] == 1
    assert mapping["NF"] == 0
    assert list(mapping) == list(VOTE_COLUMNS)
