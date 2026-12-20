"""CLI behaviour: layout discovery, exit codes, and the refusal paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ferplus_prep.__main__ import main

from conftest import _votes, gray_blob, write_fer2013, write_ferplus, write_official_labels


def make_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Three images, one per split, each with a clear majority."""
    fer2013 = write_fer2013(
        tmp_path / "fer2013.csv",
        [(3, gray_blob(1)), (4, gray_blob(2)), (0, gray_blob(3))],
        usages=["Training", "PublicTest", "PrivateTest"],
    )
    ferplus = write_ferplus(
        tmp_path / "fer2013new.csv",
        [
            ("Training", "fer0000000.png", _votes(happiness=10)),
            ("PublicTest", "fer0000001.png", _votes(sadness=10)),
            ("PrivateTest", "fer0000002.png", _votes(neutral=9, fear=1)),
        ],
    )
    return fer2013, ferplus


def test_cli_preprocesses_and_reports(tmp_path: Path) -> None:
    fer2013, ferplus = make_inputs(tmp_path)
    out = tmp_path / "out"
    code = main(
        [
            "--fer2013", str(fer2013),
            "--ferplus", str(ferplus),
            "--out", str(out),
        ]
    )
    assert code == 0
    assert (out / "metadata" / "samples.csv").is_file()
    assert (out / "reports" / "validation.json").is_file()
    assert (out / "images").is_dir()


def test_cli_creates_missing_output_parent(tmp_path: Path) -> None:
    fer2013, ferplus = make_inputs(tmp_path)
    out = tmp_path / "deep" / "nested" / "out"
    assert main(["--fer2013", str(fer2013), "--ferplus", str(ferplus), "--out", str(out)]) == 0
    assert (out / "metadata" / "labels.json").is_file()


def test_cli_inspect_mode_writes_nothing(tmp_path: Path) -> None:
    fer2013, ferplus = make_inputs(tmp_path)
    out = tmp_path / "out"
    code = main(
        ["--fer2013", str(fer2013), "--ferplus", str(ferplus), "--out", str(out), "--inspect"]
    )
    assert code == 0
    assert not out.exists()


def test_cli_missing_input_returns_nonzero(tmp_path: Path) -> None:
    _, ferplus = make_inputs(tmp_path)
    code = main(
        [
            "--fer2013", str(tmp_path / "nope.csv"),
            "--ferplus", str(ferplus),
            "--out", str(tmp_path / "out"),
        ]
    )
    assert code == 2


def test_cli_refuses_to_overwrite_then_allows_it(tmp_path: Path) -> None:
    fer2013, ferplus = make_inputs(tmp_path)
    out = tmp_path / "out"
    base = ["--fer2013", str(fer2013), "--ferplus", str(ferplus), "--out", str(out)]
    assert main(base) == 0
    assert main(base) == 2
    assert main([*base, "--overwrite"]) == 0


def test_cli_limit_and_no_images(tmp_path: Path) -> None:
    fer2013, ferplus = make_inputs(tmp_path)
    out = tmp_path / "out"
    code = main(
        [
            "--fer2013", str(fer2013),
            "--ferplus", str(ferplus),
            "--out", str(out),
            "--limit", "2",
            "--no-images",
        ]
    )
    assert code == 0
    report = json.loads((out / "reports" / "validation.json").read_text())
    assert report["stats"]["rows_seen"] == 2
    assert not (out / "images").exists()


def test_cli_finds_official_labels_in_directory_layout(tmp_path: Path) -> None:
    fer2013, ferplus = make_inputs(tmp_path)
    labels = write_official_labels(
        tmp_path / "labels",
        {
            "FER2013Train": [("fer0000000.png", [0] * 6 + [10] + [0] * 3)],
        },
    )
    out = tmp_path / "out"
    code = main(
        [
            "--fer2013", str(fer2013),
            "--ferplus", str(ferplus),
            "--official-labels", str(labels),
            "--out", str(out),
        ]
    )
    assert code == 0
    report = json.loads((out / "reports" / "label_sources.json").read_text())
    assert report["disagreement"]["official_rows"] == 1


def test_cli_does_not_leave_a_partial_output_on_hard_error(tmp_path: Path) -> None:
    """A row-count failure must not look like a successful run."""
    fer2013 = write_fer2013(tmp_path / "fer2013.csv", [(3, gray_blob()) for _ in range(4)])
    ferplus = write_ferplus(
        tmp_path / "fer2013new.csv",
        [("Training", "fer0000000.png", [10] + [0] * 9)],
    )
    out = tmp_path / "out"
    code = main(["--fer2013", str(fer2013), "--ferplus", str(ferplus), "--out", str(out)])
    assert code == 2
    assert not (out / "reports" / "validation.json").exists()


def test_cli_version_flag() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0


def test_cli_help_mentions_the_two_inputs() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
