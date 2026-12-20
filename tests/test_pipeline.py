"""End-to-end tests for the pipeline, including the join-key and loss guarantees."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ferplus_prep.constants import EMOTIONS, SPLITS
from ferplus_prep.errors import ValidationError
from ferplus_prep.pipeline import (
    PrepOptions,
    class_folder_name,
    run_preprocessing,
    write_gray_png,
)

from conftest import gray_blob, write_fer2013, write_ferplus, write_official_labels


def run(tmp_path: Path, fer2013: Path, ferplus: Path, **kwargs) -> tuple:
    options = PrepOptions(out_dir=tmp_path / "out", **kwargs)
    stats = run_preprocessing(fer2013, ferplus, options)
    return stats, tmp_path / "out"


# --------------------------------------------------------------------------- #
# Core flow
# --------------------------------------------------------------------------- #


def test_labels_are_joined_by_row_position_not_by_name(
    tiny_dataset: dict[str, Path]
) -> None:
    """The decisive test: votes must follow the row, never the name column.

    Fixture row 0 carries happiness=8/neutral=2 while its name says
    fer0000000.png; row 1 carries happiness=5/sadness=4/neutral=1 and is *named*
    fer0000001.png, but the fixture deliberately writes names that do not track
    position anywhere else. If a name were used as a key, labels would move.
    """
    stats, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
        write_images=True,
    )
    hap = class_folder_name(EMOTIONS.index("happiness"))
    names = sorted(p.name for p in (out / "images" / "train" / hap).glob("*.png"))
    # Row 0 (train, happiness) and row 1 (train, happiness after singleton removal).
    assert names == ["fer0000000.png", "fer0000001.png"]


def test_image_files_have_a_single_png_suffix(tmp_path: Path) -> None:
    """Regression: ``image_path`` once appended '.png' to a name that already had it."""
    fer2013 = write_fer2013(tmp_path / "fer2013.csv", [(3, gray_blob())])
    ferplus = write_ferplus(
        tmp_path / "fer2013new.csv",
        [("Training", "fer0000000.png", [10] + [0] * 9)],
    )
    _, out = run(tmp_path=tmp_path, fer2013=fer2013, ferplus=ferplus)
    produced = sorted(p.name for p in (out / "images").rglob("*"))
    assert "fer0000000.png" in produced
    assert not any(name.endswith(".png.png") for name in produced)


def test_pipeline_writes_every_expected_output(tiny_dataset: dict[str, Path]) -> None:
    stats, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    for relative in (
        "metadata/samples.csv",
        "metadata/label_distributions.csv",
        "metadata/labels.json",
        "reports/validation.json",
        "reports/label_sources.json",
        "reports/consistency.json",
    ):
        assert (out / relative).is_file(), relative


def test_counts_reconcile_with_no_silent_loss(tiny_dataset: dict[str, Path]) -> None:
    stats, _ = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    assert stats.rows_seen == 6
    assert stats.written + stats.skipped == stats.rows_seen
    assert stats.skipped == sum(stats.skip_reasons.values())


def test_skipped_images_are_recorded_with_reasons(tiny_dataset: dict[str, Path]) -> None:
    stats, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    with (out / "metadata" / "skipped.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == stats.skipped
    assert all(row["reason"] for row in rows)


def test_no_target_image_never_appears_in_the_imagefolder(
    tiny_dataset: dict[str, Path]
) -> None:
    """An NF image must not be filed under any emotion."""
    stats, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    produced = {p.name for p in (out / "images").rglob("*.png")}
    assert "fer0000003.png" not in produced  # NF wins
    assert "fer0000004.png" not in produced  # unknown wins
    assert "fer0000002.png" not in produced  # no strict majority


def test_split_names_come_from_the_usage_column(tiny_dataset: dict[str, Path]) -> None:
    stats, _ = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    # The fixture declares its splits explicitly (2 train, 1 valid, 3 test).
    assert stats.split_totals["train"] == 2
    assert stats.split_totals["valid"] == 1
    assert stats.split_totals["test"] == 3


def test_argmax_mode_labels_more_images_than_majority(
    tiny_dataset: dict[str, Path]
) -> None:
    majority_stats, _ = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    argmax_stats, out = run(
        tmp_path=tiny_dataset["root"] / "argmax",
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
        target_mode="argmax",
    )
    assert argmax_stats.written > majority_stats.written
    meta = json.loads((out / "metadata" / "labels.json").read_text())
    assert meta["target_mode"] == "argmax"


def test_unknown_target_mode_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        PrepOptions(out_dir=tmp_path, target_mode="softmax")


def test_refuses_to_clobber_without_overwrite(tiny_dataset: dict[str, Path]) -> None:
    run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    with pytest.raises(ValidationError):
        run(
            tmp_path=tiny_dataset["root"],
            fer2013=tiny_dataset["fer2013"],
            ferplus=tiny_dataset["ferplus"],
        )


def test_overwrite_replaces_previous_output(tiny_dataset: dict[str, Path]) -> None:
    run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    stats, _ = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
        overwrite=True,
    )
    assert stats.written > 0


def test_no_images_writes_tables_only(tiny_dataset: dict[str, Path]) -> None:
    stats, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
        write_images=False,
    )
    assert stats.written > 0
    assert not (out / "images").exists()
    assert (out / "metadata" / "samples.csv").is_file()


def test_limit_processes_only_the_requested_rows(tiny_dataset: dict[str, Path]) -> None:
    stats, _ = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
        limit=3,
    )
    assert stats.rows_seen == 3


def test_undecodable_pixels_are_skipped_not_crashed(tmp_path: Path) -> None:
    fer2013 = write_fer2013(
        tmp_path / "fer2013.csv",
        [(3, gray_blob(1)), (3, "1 2 3")],
    )
    ferplus = write_ferplus(
        tmp_path / "fer2013new.csv",
        [
            ("Training", "fer0000000.png", [10] + [0] * 9),
            ("Training", "fer0000001.png", [10] + [0] * 9),
        ],
    )
    stats, out = run(tmp_path=tmp_path, fer2013=fer2013, ferplus=ferplus)
    assert stats.written == 1
    assert stats.skipped == 1
    assert "undecodable" in " ".join(stats.skip_reasons)


def test_row_count_mismatch_is_a_hard_error(tmp_path: Path) -> None:
    """Fewer votes than images cannot be repaired by guessing."""
    fer2013 = write_fer2013(tmp_path / "fer2013.csv", [(3, gray_blob()) for _ in range(3)])
    ferplus = write_ferplus(
        tmp_path / "fer2013new.csv",
        [
            ("Training", "fer0000000.png", [10] + [0] * 9),
            ("Training", "fer0000001.png", [10] + [0] * 9),
        ],
    )
    with pytest.raises(ValidationError):
        run(tmp_path=tmp_path, fer2013=fer2013, ferplus=ferplus)


def test_include_unlabeled_writes_the_rejected_images(tmp_path: Path) -> None:
    fer2013 = write_fer2013(
        tmp_path / "fer2013.csv", [(3, gray_blob(9))], usages=["Training"]
    )
    ferplus = write_ferplus(
        tmp_path / "fer2013new.csv",
        [("Training", "fer0000000.png", [0] * 9 + [10])],
    )
    stats, out = run(
        tmp_path=tmp_path,
        fer2013=fer2013,
        ferplus=ferplus,
        include_unlabeled=True,
    )
    assert stats.skipped == 1
    assert (out / "images_unlabeled" / "train" / "fer0000000.png").is_file()


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #


def test_consistency_report_shows_position_beating_name(
    tiny_dataset: dict[str, Path]
) -> None:
    """On a fixture whose names are deliberately shifted, position must win."""
    _, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    report = json.loads((out / "reports" / "consistency.json").read_text())
    pos = report["by_row_position"]["rate"]
    name = report["by_image_name_column"]["rate"]
    assert pos is not None and name is not None
    assert pos >= name


def test_label_sources_report_catches_the_disagreement(tmp_path: Path) -> None:
    fer2013 = write_fer2013(tmp_path / "fer2013.csv", [(3, gray_blob()) for _ in range(2)])
    ferplus = write_ferplus(
        tmp_path / "fer2013new.csv",
        [
            ("Training", "fer0000000.png", [10] + [0] * 9),
            ("Training", "fer0000001.png", [0] * 4 + [10] + [0] * 5),
        ],
    )
    official = write_official_labels(
        tmp_path / "labels",
        {
            "FER2013Train": [
                ("fer0000000.png", [0] * 6 + [10] + [0] * 3),  # differs on purpose
                ("fer0000001.png", [0] * 4 + [10] + [0] * 5),
            ]
        },
    )
    options = PrepOptions(out_dir=tmp_path / "out")
    run_preprocessing(
        fer2013,
        ferplus,
        options,
        official_label_paths=[official / "FER2013Train" / "label.csv"],
    )
    report = json.loads((tmp_path / "out" / "reports" / "label_sources.json").read_text())
    assert report["disagreement"]["differing_vote_vectors"] == 1
    assert report["disagreement"]["names_in_both"] == 2


def test_labels_json_records_the_run(tiny_dataset: dict[str, Path]) -> None:
    _, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    meta = json.loads((out / "metadata" / "labels.json").read_text())
    assert meta["emotions"]["0"] == "neutral"
    assert meta["vote_columns"][-1] == "NF"
    assert meta["class_folder_names"]["1"] == "01_happiness"
    assert set(meta["processed_counts"]) == set(SPLITS)


def test_validation_report_is_complete_and_consistent(
    tiny_dataset: dict[str, Path]
) -> None:
    _, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    report = json.loads((out / "reports" / "validation.json").read_text())
    assert report["complete"] is True
    stats = report["stats"]
    assert stats["rows_seen"] == stats["written"] + stats["skipped"]


# --------------------------------------------------------------------------- #
# Pixel writing
# --------------------------------------------------------------------------- #


def test_write_gray_png_is_lossless(tmp_path: Path) -> None:
    from PIL import Image

    values = bytes(range(256)) * 9
    data = values[: 48 * 48]
    destination = tmp_path / "x.png"
    write_gray_png(data, destination)
    image = Image.open(destination)
    assert image.mode == "L"
    assert image.size == (48, 48)
    assert image.tobytes() == data


def test_samples_csv_columns_are_stable(tiny_dataset: dict[str, Path]) -> None:
    _, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    with (out / "metadata" / "samples.csv").open(newline="") as handle:
        header = next(csv.reader(handle))
    assert header[0] == "image_id"
    assert "source_index" in header
    assert "sha256_pixels" in header
    assert sum(1 for c in header if c.startswith("p_")) == len(EMOTIONS)
    assert sum(1 for c in header if c.startswith("vote_")) == 10


def test_soft_targets_sum_to_one_when_present(tiny_dataset: dict[str, Path]) -> None:
    _, out = run(
        tmp_path=tiny_dataset["root"],
        fer2013=tiny_dataset["fer2013"],
        ferplus=tiny_dataset["ferplus"],
    )
    with (out / "metadata" / "samples.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            total = sum(float(row[f"p_{name}"]) for name in EMOTIONS)
            # Six decimals per column, so allow the rounding residue rather than
            # demanding an exact 1.0.
            assert total == pytest.approx(1.0, abs=1e-5) or total == 0.0
