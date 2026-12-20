"""Shared fixtures: synthetic FER2013 / FER+ inputs, no network, no real dataset.

Every fixture builds the smallest possible archive that still exercises the real
code paths, so the suite runs in CI without downloading 300 MB or requiring the
original data.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from ferplus_prep.constants import EMOTIONS, VOTE_COLUMNS


def _votes(**kwargs: int) -> list[int]:
    """Build a 10-slot vote vector from emotion names, padded with zeros."""
    counts = {name: 0 for name in VOTE_COLUMNS}
    for key, value in kwargs.items():
        counts[key] = value
    return [counts[name] for name in VOTE_COLUMNS]


def ferplus_header() -> list[str]:
    return ["Usage", "Image name", *VOTE_COLUMNS]


def write_fer2013(
    path: Path, rows: list[tuple[int, str]], usages: list[str] | None = None
) -> Path:
    """Write a minimal ``fer2013.csv``.

    Each row is ``(emotion_id, pixel_blob)``; ``pixel_blob`` may be ``""`` to
    produce a deliberately undecodable row. ``usages`` gives the FER2013 ``Usage``
    string per row; when omitted rows cycle Training/PublicTest/PrivateTest, which
    is only useful when the test does not care which split a row lands in.
    """
    if usages is not None and len(usages) != len(rows):
        raise ValueError("usages and rows must be the same length")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["emotion", "pixels", "Usage"])
        for index, (emotion, blob) in enumerate(rows):
            if usages is not None:
                usage = usages[index]
            elif index % 3 == 0:
                usage = "PublicTest"
            elif index % 3 == 2:
                usage = "PrivateTest"
            else:
                usage = "Training"
            writer.writerow([emotion, blob, usage])
    return path


def gray_blob(value: int = 0) -> str:
    return " ".join([str(value)] * (48 * 48))


def write_ferplus(path: Path, rows: list[tuple[str, str, list[int]]], *, width: int | None = None) -> Path:
    """Write a minimal ``fer2013new.csv`` from ``(usage, name, votes)`` triples."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(ferplus_header())
        for usage, name, votes in rows:
            row = [usage, name, *votes]
            if width is not None:
                row = row[:width]
            writer.writerow(row)
    return path


def write_official_labels(root: Path, mapping: dict[str, list[tuple[str, list[int]]]]) -> Path:
    """Write ``FER2013*/label.csv`` files under ``root``."""
    for folder, rows in mapping.items():
        directory = root / folder
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "label.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            for name, votes in rows:
                writer.writerow([name, "(0, 0, 48, 48)", *votes])
    return root


# --------------------------------------------------------------------------- #
# Ready-made datasets
# --------------------------------------------------------------------------- #


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> dict[str, Path]:
    """A 6-image dataset exercising every target outcome.

    Index 0: clear happiness majority -> labelled (train)
    Index 1: votes 4/3/2/1 but singletons removed -> still likely a label
    Index 2: no strict majority -> skipped
    Index 3: NF wins -> skipped
    Index 4: unknown wins -> skipped
    Index 5: clear sadness majority -> labelled
    """
    fer_rows = [
        (3, gray_blob(10)),
        (3, gray_blob(20)),
        (0, gray_blob(30)),
        (0, gray_blob(40)),
        (0, gray_blob(50)),
        (4, gray_blob(60)),
    ]
    ferplus_rows = [
        ("Training", "fer0000000.png", _votes(happiness=8, neutral=2)),
        ("Training", "fer0000001.png", _votes(happiness=5, sadness=4, neutral=1)),
        ("PublicTest", "fer0000002.png", _votes(happiness=4, sadness=3, neutral=2, anger=1)),
        ("PrivateTest", "fer0000003.png", _votes(NF=9, neutral=1)),
        ("PrivateTest", "fer0000004.png", _votes(unknown=7, sadness=2, neutral=1)),
        ("PrivateTest", "fer0000005.png", _votes(sadness=10)),
    ]
    # The Usage column must agree with the fixture's own label rows: the labels are
    # indexed by row position, so a mismatched split would make the fixture lie.
    usages = ["Training", "Training", "PublicTest", "PrivateTest", "PrivateTest", "PrivateTest"]

    fer2013 = write_fer2013(tmp_path / "fer2013.csv", fer_rows, usages=usages)
    ferplus = write_ferplus(tmp_path / "fer2013new.csv", ferplus_rows)
    return {"fer2013": fer2013, "ferplus": ferplus, "root": tmp_path}


@pytest.fixture
def malformed_dataset(tmp_path: Path) -> dict[str, Path]:
    """A dataset with a blank name, a duplicate name, and an odd vote sum."""
    fer_rows = [(3, gray_blob(1)) for _ in range(4)]
    ferplus_rows = [
        ("Training", "fer0000000.png", _votes(happiness=10)),
        ("Training", "", _votes(NF=10)),
        ("Training", "fer0000000.png", _votes(sadness=10)),
        ("Training", "fer0000003.png", _votes(happiness=3, sadness=3)),
    ]
    fer2013 = write_fer2013(tmp_path / "fer2013.csv", fer_rows)
    ferplus = write_ferplus(tmp_path / "fer2013new.csv", ferplus_rows)
    return {"fer2013": fer2013, "ferplus": ferplus, "root": tmp_path}


def make_row(usage: str, name: str, **votes: int) -> tuple[str, str, list[int]]:
    return (usage, name, _votes(**votes))


__all__ = [
    "EMOTIONS",
    "VOTE_COLUMNS",
    "ferplus_header",
    "gray_blob",
    "make_row",
    "write_fer2013",
    "write_ferplus",
    "write_official_labels",
]
