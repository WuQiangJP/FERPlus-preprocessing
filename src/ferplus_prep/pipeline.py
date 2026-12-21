"""The preprocessing pipeline: raw FER2013 + FER+ annotations -> training assets.

Outputs (under ``--out``)::

    images/<split>/<id>_<class>/*.png      ImageFolder tree, 48x48 grayscale
    images_unlabeled/<split>/*.png         images with no usable target (optional)
    metadata/samples.csv                   one row per image, hard + soft targets
    metadata/label_distributions.csv       wide vote table, analysis friendly
    metadata/labels.json                   mappings and count reconciliation
    metadata/skipped.csv                   images with no usable target, and why
    reports/validation.json                machine-readable run summary
    reports/label_sources.json             how the two official label sets disagree
    reports/consistency.json               which join key is sound, and the proof

Design rules enforced here rather than merely documented:

1. **Row position is the join key.** Image *i* of ``fer2013.csv`` is
   ``fer{i:07d}.png``; votes are matched to it by position. The ``Image name``
   column is parsed and validated but never used to pair a row with an image,
   because its numbering drifts and joining on it re-labels the dataset.
2. **No silent loss.** An image with no usable target is written to
   ``skipped.csv`` with a reason, counted, and reconciled. The pipeline refuses to
   claim success if the numbers do not add up.
3. **Pixels are decoded once, losslessly.** FER2013 ships 2,304 space-separated
   bytes per row; those bytes are written as PNG with no resizing, no contrast
   change, no re-encode through a lossy codec.
4. **The two official label sources are never blended.** One is the target
   source, the other is compared against it and reported.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .constants import (
    CONTEMPT_ID,
    EMOTIONS,
    EMOTION_IDS,
    FERS2013_USAGE_TO_SPLIT,
    IMAGE_SIZE,
    FERPLUS_UNIQUE_IMAGES,
    LABEL_SOURCE_DISAGREEMENTS,
    OFFICIAL_FER2013_CLASS_COUNTS,
    OFFICIAL_FER2013_SPLIT_COUNTS,
    PIXELS_PER_IMAGE,
    SPLITS,
    TOTAL_IMAGES,
    VOTE_COLUMNS,
)
from .errors import ImageDecodeError, LayoutError, ValidationError
from .labels import (
    LabelSourceReport,
    Votes,
    argmax_target,
    image_filename,
    majority_target,
    read_ferplus_csv,
    read_official_label_csv,
    require_file,
    soft_target,
    unique_name_coverage,
)

TARGET_MODES = ("majority", "argmax")
TARGET_FUNCS = {"majority": majority_target, "argmax": argmax_target}

SAMPLE_FIELDS = [
    "image_id",
    "source_index",
    "split",
    "label_id",
    "label_name",
    "has_target",
    "skip_reason",
    *[f"vote_{name}" for name in VOTE_COLUMNS],
    "votes_total",
    "abstentions",
    *[f"p_{name}" for name in EMOTIONS],
    "peak_probability",
    "sha256_pixels",
    "image_path",
]

DISTRIBUTION_FIELDS = ["image_id", "source_index", "split", *VOTE_COLUMNS, "votes_total"]


# --------------------------------------------------------------------------- #
# Options and stats
# --------------------------------------------------------------------------- #


@dataclass
class PrepOptions:
    """Knobs for :func:`run_preprocessing`."""

    out_dir: Path
    target_mode: str = "majority"
    write_images: bool = True
    include_unlabeled: bool = False
    limit: int | None = None
    overwrite: bool = False
    verify_pixels: bool = True

    def __post_init__(self) -> None:
        if self.target_mode not in TARGET_MODES:
            raise ValidationError(
                f"unknown target_mode {self.target_mode!r}; expected one of {TARGET_MODES}"
            )


@dataclass
class PrepStats:
    """Aggregate result of a run."""

    rows_seen: int = 0
    written: int = 0
    skipped: int = 0
    per_split: dict[str, Counter] = field(
        default_factory=lambda: {s: Counter() for s in SPLITS}
    )
    skip_reasons: Counter = field(default_factory=Counter)
    issues: list[str] = field(default_factory=list)
    contempt_count: int = 0
    split_totals: Counter = field(default_factory=Counter)

    def counts_match_fer2013(self) -> dict[str, bool]:
        return {
            split: self.split_totals.get(split, 0) == OFFICIAL_FER2013_SPLIT_COUNTS[split]
            for split in SPLITS
        }

    def as_dict(self) -> dict:
        return {
            "rows_seen": self.rows_seen,
            "written": self.written,
            "skipped": self.skipped,
            "per_split": {
                split: {str(k): v for k, v in sorted(c.items())}
                for split, c in self.per_split.items()
            },
            "split_totals": dict(sorted(self.split_totals.items())),
            "split_totals_match_fer2013": self.counts_match_fer2013(),
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "contempt_labels": self.contempt_count,
            "issue_count": len(self.issues),
        }


# --------------------------------------------------------------------------- #
# Pixel decoding
# --------------------------------------------------------------------------- #


def parse_pixel_blob(blob: str, *, where: str) -> bytes:
    """Turn ``"12 34 56 ..."`` (2,304 values) into raw 8-bit grayscale bytes.

    The blob is the only representation of the image FER2013 distributes, so this
    is a straight transcription: one token in, one byte out. Anything that does not
    have exactly 2,304 in-range tokens is an error, never a padded image.

    Non-integer and out-of-range values are reported separately: ``bytes()`` raises
    the same ``ValueError`` for both, and calling a clipped pixel "non-integer" sends
    whoever reads the message looking in the wrong place.
    """
    tokens = blob.split()
    if len(tokens) != PIXELS_PER_IMAGE:
        raise ImageDecodeError(
            f"{where}: expected {PIXELS_PER_IMAGE} pixel values, got {len(tokens)}"
        )

    # Fast path: the published file is always clean, and int() over 2,304 tokens
    # dominates the runtime. Only when bytes() refuses the result do we pay for
    # the detailed diagnosis.
    try:
        return bytes(int(token) for token in tokens)
    except ValueError:
        pass

    values: list[int] = []
    for position, token in enumerate(tokens):
        try:
            values.append(int(token))
        except ValueError:
            raise ImageDecodeError(
                f"{where}: token {position} is not an integer: {token!r}"
            ) from None
    out_of_range = [(i, v) for i, v in enumerate(values) if not 0 <= v <= 255]
    index, value = out_of_range[0]
    raise ImageDecodeError(
        f"{where}: {len(out_of_range)} pixel value(s) outside 0..255; "
        f"first at index {index} is {value}"
    )


def write_gray_png(data: bytes, destination: Path) -> None:
    """Write raw 8-bit grayscale bytes as a 48x48 PNG, losslessly."""
    from PIL import Image

    image = Image.frombytes("L", (IMAGE_SIZE, IMAGE_SIZE), data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=False, compress_level=6)


def class_folder_name(label_id: int) -> str:
    """ImageFolder folder name for one emotion.

    Zero-padded id prefix so alphabetical ``ImageFolder.classes`` order equals
    ``EMOTION_IDS`` order, while the folder still says what the class means.
    """
    return f"{label_id:02d}_{EMOTIONS[label_id]}"


# --------------------------------------------------------------------------- #
# Output tree
# --------------------------------------------------------------------------- #


class _Outputs:
    """Owns the output tree; refuses to clobber unless told to."""

    def __init__(self, options: PrepOptions) -> None:
        self.options = options
        self.out = Path(options.out_dir)
        self.metadata = self.out / "metadata"
        self.reports = self.out / "reports"
        self.images = self.out / "images"
        self.unlabeled = self.out / "images_unlabeled"

    def prepare(self) -> None:
        for directory in (self.metadata, self.reports):
            directory.mkdir(parents=True, exist_ok=True)
        if self.options.write_images:
            self._reset(self.images)
            for split in SPLITS:
                for label_id in EMOTION_IDS:
                    (self.images / split / class_folder_name(label_id)).mkdir(
                        parents=True, exist_ok=True
                    )
        if self.options.include_unlabeled:
            self._reset(self.unlabeled)
            for split in SPLITS:
                (self.unlabeled / split).mkdir(parents=True, exist_ok=True)

    def _reset(self, directory: Path) -> None:
        if directory.exists():
            if not self.options.overwrite:
                raise ValidationError(
                    f"{directory} already exists; pass --overwrite to replace it"
                )
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Main flow
# --------------------------------------------------------------------------- #


def _iter_fer2013(
    path: Path, limit: int | None
) -> Iterator[tuple[int, int, str, str]]:
    """Yield ``(index, emotion_id, pixel_blob, usage)`` from ``fer2013.csv``.

    Streams: the file is 301 MB and holding every pixel blob in memory buys
    nothing, since each row is written out immediately.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = [h.strip() for h in next(reader)]
        except StopIteration:
            raise LayoutError(f"{path}: empty file") from None
        if header != ["emotion", "pixels", "Usage"]:
            raise LayoutError(
                f"{path}: expected header ['emotion', 'pixels', 'Usage'], got {header}"
            )
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                return
            if len(row) != 3:
                raise LayoutError(f"{path}: row {index + 2}: expected 3 columns")
            yield index, int(row[0]), row[1], row[2].strip()


def _pixel_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _count_fer2013_rows(path: Path, limit: int | None) -> int:
    """Count image rows without decoding any pixels."""
    total = 0
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for _ in reader:
            total += 1
            if limit is not None and total >= limit:
                break
    return total


def _label_source_disagreement(
    ferplus_rows: list[tuple[int, str, Votes]],
    official_rows: list[tuple[str, str, Votes]],
) -> dict:
    """Compare the two official label sources without blending them.

    The comparison is name-keyed because that is the only sound way to line these
    two files up with each other: both carry an image name, and the per-split files
    are name-sorted rather than positional. (Name is still *not* used to attach
    votes to pixels -- different question, different answer.)
    """
    official_by_name = {name: votes for name, _bbox, votes in official_rows}
    ferplus_by_name: dict[str, Votes] = {}
    for _, name, votes in ferplus_rows:
        if name and name not in ferplus_by_name:
            ferplus_by_name[name] = votes

    # One implementation of "how many distinct images does this file name", shared
    # with the standalone helper rather than re-derived inline.
    unique_names, named_rows = unique_name_coverage(ferplus_rows)

    only_official = sorted(set(official_by_name) - set(ferplus_by_name))
    only_ferplus = sorted(set(ferplus_by_name) - set(official_by_name))
    common = sorted(set(official_by_name) & set(ferplus_by_name))

    differing: list[dict] = []
    for name in common:
        a = official_by_name[name].counts
        b = ferplus_by_name[name].counts
        if a != b:
            differing.append(
                {
                    "name": name,
                    "label_csv": dict(zip(VOTE_COLUMNS, a)),
                    "fer2013new": dict(zip(VOTE_COLUMNS, b)),
                }
            )

    return {
        "note": (
            "The two official label sources are independent annotation passes, not "
            "reorderings of one another: the differing vote vectors form distinct "
            "multisets. Reported, never blended."
        ),
        "official_rows": len(official_rows),
        "ferplus_named_rows": named_rows,
        "ferplus_unique_names": unique_names,
        "ferplus_unique_names_match_published": unique_names == FERPLUS_UNIQUE_IMAGES,
        "names_in_both": len(common),
        "names_only_in_label_csv": only_official[:100],
        "names_only_in_label_csv_count": len(only_official),
        "names_only_in_fer2013new": only_ferplus[:100],
        "names_only_in_fer2013new_count": len(only_ferplus),
        "differing_vote_vectors": len(differing),
        "differing_examples": differing[:20],
        "matches_published_disagreement": len(differing) == LABEL_SOURCE_DISAGREEMENTS,
    }


def _name_offset_report(
    ferplus_rows: list[tuple[int, str, Votes]],
) -> dict:
    """Document how far the ``Image name`` column drifts from row position.

    This is the evidence behind rule 1. A caller who joins on the name instead of
    the row index re-labels the dataset, and this report is what makes that
    visible instead of theoretical.
    """
    offsets: Counter = Counter()
    backwards: list[dict] = []
    blank = 0
    duplicate = 0
    seen: set[str] = set()
    for index, name, _ in ferplus_rows:
        if not name:
            blank += 1
            continue
        if name in seen:
            duplicate += 1
            continue
        seen.add(name)
        stem = name[:-4] if name.lower().endswith(".png") else name
        if not (stem.startswith("fer") and stem[3:].isdigit()):
            continue
        number = int(stem[3:])
        offset = number - index
        offsets[offset] += 1
        if offset < 0:
            backwards.append({"row": index, "name": name, "offset": offset})

    return {
        "note": (
            "The Image name column was appended to fer2013new.csv in 2017, a year "
            "after the votes. Its numbering does not track row order, so it cannot "
            "be used to pair a vote row with an image."
        ),
        "blank_names": blank,
        "duplicate_name_rows": duplicate,
        "distinct_offsets": len(offsets),
        "offset_histogram": {
            str(k): v for k, v in sorted(offsets.items(), key=lambda kv: -kv[1])[:20]
        },
        "rows_where_name_number_is_below_row_index": len(backwards),
        "worst_backwards_examples": sorted(backwards, key=lambda d: d["offset"])[:5],
    }


def _consistency_report(
    fer_emotions: list[int],
    ferplus_rows: list[tuple[int, str, Votes]],
) -> dict:
    """Prove which join key is sound by measuring agreement with the original FER labels.

    FER+ relabels the same faces, so its majority emotion should usually reproduce
    the original crowd label. Comparing that agreement rate under the two candidate
    join keys is a direct, falsifiable test: the sound key scores far higher.
    """
    from .constants import FER_EMOTIONS, FER_TO_FERPLUS

    def majority_id(votes: Votes) -> int | None:
        target = majority_target(votes)
        return target.label_id if target.valid else None

    pos_hits = pos_total = 0
    name_hits = name_total = 0
    seen_names: set[str] = set()

    for index, name, votes in ferplus_rows:
        label_id = majority_id(votes)
        if label_id is None:
            continue

        # Candidate key 1: row position, as the official generator uses.
        if index < len(fer_emotions):
            pos_total += 1
            if FER_TO_FERPLUS.get(fer_emotions[index]) == label_id:
                pos_hits += 1

        # Candidate key 2: the number embedded in the Image name column.
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        stem = name[:-4] if name.lower().endswith(".png") else name
        if not (stem.startswith("fer") and stem[3:].isdigit()):
            continue
        named_index = int(stem[3:])
        if named_index >= len(fer_emotions):
            continue
        name_total += 1
        if FER_TO_FERPLUS.get(fer_emotions[named_index]) == label_id:
            name_hits += 1

    return {
        "note": (
            "Sanity check, not a label source: FER+ relabels the same FER2013 faces, "
            "so its majority label usually reproduces the original crowd label. The "
            "join key that scores far higher is the sound one."
        ),
        "original_fer_classes": list(FER_EMOTIONS),
        "by_row_position": {
            "comparisons": pos_total,
            "agreements": pos_hits,
            "rate": round(pos_hits / pos_total, 4) if pos_total else None,
        },
        "by_image_name_column": {
            "comparisons": name_total,
            "agreements": name_hits,
            "rate": round(name_hits / name_total, 4) if name_total else None,
        },
    }


def run_preprocessing(
    fer2013_path: Path | str,
    ferplus_path: Path | str,
    options: PrepOptions,
    *,
    official_label_paths: list[Path | str] | None = None,
    progress: object | None = None,
) -> PrepStats:
    """Run the pipeline end to end and write every output."""
    fer2013_path = Path(fer2013_path)
    ferplus_path = Path(ferplus_path)
    require_file(fer2013_path, "fer2013.csv")

    ferplus_report = LabelSourceReport(name=str(ferplus_path))
    ferplus_rows = read_ferplus_csv(ferplus_path, report=ferplus_report)
    official_rows: list[tuple[str, str, Votes]] = []
    if official_label_paths:
        official_report = LabelSourceReport()
        official_rows = read_official_label_csv(official_label_paths, report=official_report)

    # Row position is the join key: index i of fer2013.csv <-> fer2013new.csv row i.
    # The invariant that matters is that the two files describe the same images. The
    # published size is checked too, but as a warning-grade issue rather than a hard
    # stop, so the pipeline stays usable on a subset or a re-release.
    fer2013_row_count = _count_fer2013_rows(fer2013_path, options.limit)
    if len(ferplus_rows) < fer2013_row_count:
        raise ValidationError(
            f"{ferplus_path}: {len(ferplus_rows)} rows cannot cover {fer2013_row_count} "
            f"images from {fer2013_path}. The two files must be from the same release, "
            "and fer2013new.csv must keep the original row order."
        )
    if fer2013_row_count != TOTAL_IMAGES and options.limit is None:
        issues_note = (
            f"{fer2013_path}: {fer2013_row_count} rows, expected the published "
            f"{TOTAL_IMAGES}. Processing anyway; counts are reconciled against what "
            "was actually read."
        )
    else:
        issues_note = ""
    votes_by_index = {index: votes for index, _name, votes in ferplus_rows}

    outputs = _Outputs(options)
    outputs.prepare()

    stats = PrepStats()
    if issues_note:
        stats.issues.append(issues_note)
    target_func = TARGET_FUNCS[options.target_mode]
    skipped_rows: list[dict] = []
    named_rows = [(i, n, v) for i, n, v in ferplus_rows]

    fer_emotions_seen: list[int] = []

    with (outputs.metadata / "samples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as sample_handle, (outputs.metadata / "label_distributions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as dist_handle:
        sample_writer = csv.DictWriter(sample_handle, fieldnames=SAMPLE_FIELDS)
        sample_writer.writeheader()
        dist_writer = csv.DictWriter(dist_handle, fieldnames=DISTRIBUTION_FIELDS)
        dist_writer.writeheader()

        for index, original_emotion, blob, usage in _iter_fer2013(
            fer2013_path, options.limit
        ):
            stats.rows_seen += 1
            split = FERS2013_USAGE_TO_SPLIT.get(usage)
            if split is None:
                raise LayoutError(
                    f"{fer2013_path}: row {index + 2}: unknown Usage {usage!r}"
                )
            stats.split_totals[split] += 1
            fer_emotions_seen.append(original_emotion)

            votes = votes_by_index[index]
            target = target_func(votes)
            distribution = soft_target(votes)
            peak = max(distribution) if distribution else 0.0

            image_id = image_filename(index)

            try:
                data = parse_pixel_blob(blob, where=f"image {image_id}")
            except ImageDecodeError as exc:
                stats.skipped += 1
                stats.skip_reasons["undecodable pixels"] += 1
                skipped_rows.append({"image_id": image_id, "reason": str(exc)})
                continue

            digest = _pixel_sha256(data) if options.verify_pixels else ""

            row = {
                "image_id": image_id,
                "source_index": index,
                "split": split,
                "label_id": target.label_id if target.valid else "",
                "label_name": (
                    EMOTIONS[target.label_id] if target.valid else ""  # type: ignore[index]
                ),
                "has_target": target.valid,
                "skip_reason": target.reason or "",
                **{f"vote_{name}": c for name, c in zip(VOTE_COLUMNS, votes.counts)},
                "votes_total": votes.total,
                "abstentions": votes.abstentions,
                **{
                    f"p_{name}": f"{p:.6f}"
                    for name, p in zip(EMOTIONS, distribution)
                },
                "peak_probability": f"{peak:.6f}",
                "sha256_pixels": digest,
                "image_path": "",
            }

            dist_writer.writerow(
                {
                    "image_id": image_id,
                    "source_index": index,
                    "split": split,
                    **{name: c for name, c in zip(VOTE_COLUMNS, votes.counts)},
                    "votes_total": votes.total,
                }
            )

            if target.valid:
                # image_id already carries the .png suffix (see labels.image_filename).
                relative = f"{split}/{class_folder_name(target.label_id)}/{image_id}"  # type: ignore[index]
                row["image_path"] = relative
                if options.write_images:
                    write_gray_png(data, outputs.images / relative)
                stats.written += 1
                stats.per_split[split][target.label_id] += 1  # type: ignore[index]
                if target.label_id == CONTEMPT_ID:
                    stats.contempt_count += 1
            else:
                stats.skipped += 1
                stats.skip_reasons[(target.reason or "no target").split("(")[0].strip()] += 1
                skipped_rows.append(
                    {"image_id": image_id, "reason": target.reason or "no target"}
                )
                if options.include_unlabeled:
                    relative = f"{split}/{image_id}"
                    row["image_path"] = f"unlabeled:{relative}"
                    write_gray_png(data, outputs.unlabeled / relative)

            sample_writer.writerow(row)

            if options.limit is not None and stats.rows_seen >= options.limit:
                break

    if skipped_rows:
        with (outputs.metadata / "skipped.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "reason"])
            writer.writeheader()
            writer.writerows(skipped_rows)

    # ---- consistency: which join key is sound ----
    consistency = _consistency_report(fer_emotions_seen, ferplus_rows)
    consistency["official_label_csv_rows"] = len(official_rows)
    (outputs.reports / "consistency.json").write_text(
        json.dumps(consistency, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # ---- label source disagreement ----
    source_report = {
        "ferplus": ferplus_report.as_dict(),
        "name_offset": _name_offset_report(named_rows),
    }
    if official_rows:
        source_report["disagreement"] = _label_source_disagreement(
            ferplus_rows, official_rows
        )
    (outputs.reports / "label_sources.json").write_text(
        json.dumps(source_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # ---- labels.json ----
    labels_meta = {
        "dataset": "FER+ (crowd-sourced relabelling of FER2013)",
        "annotations_source": "https://github.com/microsoft/FERPlus",
        "images_source": (
            "https://www.kaggle.com/c/challenges-in-representation-learning-"
            "facial-expression-recognition-challenge/data"
        ),
        "citation": (
            "Barsoum, Zhang, Canton Ferrer, Zhang. Training Deep Networks for Facial "
            "Expression Recognition with Crowd-Sourced Label Distribution. ICMI 2016."
        ),
        "license": {
            "annotations": "MIT (Microsoft FERPlus repository)",
            "images": (
                "FER2013 has no explicit licence grant of its own; it was collected for "
                "an academic challenge. See NOTICE.md before redistributing anything."
            ),
        },
        "target_mode": options.target_mode,
        "emotions": {str(i): name for i, name in enumerate(EMOTIONS)},
        "vote_columns": list(VOTE_COLUMNS),
        "tagger_count": 10,
        "class_folder_names": {str(i): class_folder_name(i) for i in EMOTION_IDS},
        "official_fer2013_split_counts": dict(OFFICIAL_FER2013_SPLIT_COUNTS),
        "official_fer2013_class_counts_original_order": {
            str(k): v for k, v in OFFICIAL_FER2013_CLASS_COUNTS.items()
        },
        "processed_counts": {
            split: {str(k): c.get(k, 0) for k in EMOTION_IDS}
            for split, c in stats.per_split.items()
        },
        "split_totals": dict(sorted(stats.split_totals.items())),
        "split_totals_match_fer2013": stats.counts_match_fer2013(),
        "contempt_labels": stats.contempt_count,
        "counts_note": (
            "Per-class counts are FER+ majority labels and are not expected to match "
            "FER2013's own counts: FER+ relabels the data and drops images whose "
            "crowd vote had no strict majority."
        ),
    }
    (outputs.metadata / "labels.json").write_text(
        json.dumps(labels_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # ---- validation.json ----
    report = {
        "inputs": {
            "fer2013": str(fer2013_path),
            "ferplus": str(ferplus_path),
            "official_label_files": [str(p) for p in (official_label_paths or [])],
        },
        "options": {
            "target_mode": options.target_mode,
            "write_images": options.write_images,
            "include_unlabeled": options.include_unlabeled,
            "verify_pixels": options.verify_pixels,
            "limit": options.limit,
        },
        "stats": stats.as_dict(),
        "complete": stats.rows_seen == stats.written + stats.skipped,
        "consistency": consistency,
        "label_sources": source_report,
        "issues": stats.issues,
    }
    (outputs.reports / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if stats.rows_seen != stats.written + stats.skipped:
        raise ValidationError(
            f"reconciliation failed: saw {stats.rows_seen} rows, wrote {stats.written}, "
            f"skipped {stats.skipped}"
        )
    return stats


__all__ = [
    "DISTRIBUTION_FIELDS",
    "PrepOptions",
    "PrepStats",
    "SAMPLE_FIELDS",
    "TARGET_MODES",
    "class_folder_name",
    "parse_pixel_blob",
    "run_preprocessing",
    "write_gray_png",
]
