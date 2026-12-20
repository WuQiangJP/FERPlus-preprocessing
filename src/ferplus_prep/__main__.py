"""Command line entry point: ``python -m ferplus_prep``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .constants import EMOTIONS, EMOTION_IDS, SPLITS, TOTAL_IMAGES, VOTE_COLUMNS
from .errors import FerPlusError
from .labels import (
    LabelSourceReport,
    majority_target,
    read_fer2013_rows,
    read_ferplus_csv,
    soft_target,
)
from .pipeline import PrepOptions, TARGET_MODES, class_folder_name, run_preprocessing

DEFAULT_LABEL_FILES = {
    "train": "FER2013Train/label.csv",
    "valid": "FER2013Valid/label.csv",
    "test": "FER2013Test/label.csv",
}

#: Flat alternative, for a directory that holds the three files side by side
#: (e.g. files fetched individually with ``curl -O``).
FLAT_LABEL_FILES = {
    "train": "FER2013Train.label.csv",
    "valid": "FER2013Valid.label.csv",
    "test": "FER2013Test.label.csv",
}


def _find_label_files(root: Path) -> list[Path]:
    """Locate the official ``label.csv`` files under ``root``.

    Supports the upstream directory layout (``FER2013Train/label.csv``), a flat
    directory holding ``FER2013Train.label.csv`` next to its siblings, and an
    arbitrary directory of ``*label*.csv`` files. A partial set is accepted: the
    comparison report simply covers the splits that are present, which is more
    useful than refusing a directory that holds only the train split.
    """
    found: list[Path] = []
    seen: set[Path] = set()
    for layout in (DEFAULT_LABEL_FILES, FLAT_LABEL_FILES):
        for relative in layout.values():
            candidate = root / relative
            if candidate.is_file() and candidate not in seen:
                found.append(candidate)
                seen.add(candidate)
    if found:
        return found

    loose = sorted(p for p in root.glob("*label*.csv") if p.is_file())
    return loose


def _split_of(path: Path) -> str:
    """Infer ``train`` / ``valid`` / ``test`` from a label-file name or parent."""
    text = f"{path.parent.name}/{path.name}".lower()
    if "train" in text:
        return "train"
    if "valid" in text:
        return "valid"
    if "test" in text:
        return "test"
    return "unknown"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ferplus-prep",
        description=(
            "Preprocess the FER2013 images plus the FER+ crowd-sourced annotations "
            "into validated tables and a training-ready image tree."
        ),
    )
    parser.add_argument("--fer2013", type=Path, help="path to fer2013.csv (the images)")
    parser.add_argument("--ferplus", type=Path, help="path to fer2013new.csv (the FER+ votes)")
    parser.add_argument(
        "--official-labels",
        type=Path,
        help=(
            "directory holding FER2013Train/ FER2013Valid/ FER2013Test/ label.csv, for "
            "the disagreement report (optional)"
        ),
    )
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument(
        "--target",
        choices=TARGET_MODES,
        default="majority",
        help="how to turn 10 votes into one label (default: majority, the official rule)",
    )
    parser.add_argument("--limit", type=int, default=None, help="process only N images")
    parser.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    parser.add_argument(
        "--include-unlabeled",
        action="store_true",
        help="also write images that have no usable target, under images_unlabeled/",
    )
    parser.add_argument("--no-images", action="store_true", help="tables only, write no PNGs")
    parser.add_argument("--inspect", action="store_true", help="report inputs only, write nothing")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="print the version and exit",
    )
    return parser


def _inspect(args: argparse.Namespace, as_json: bool) -> int:
    """Report the inputs without writing anything."""
    ferplus_report = LabelSourceReport()
    ferplus_rows = read_ferplus_csv(args.ferplus, report=ferplus_report)
    fer_rows = read_fer2013_rows(args.fer2013) if args.fer2013 else []

    usage_counts: dict[str, int] = {}
    emotion_counts: dict[int, int] = {}
    for emotion, _blob, usage in fer_rows:
        usage_counts[usage] = usage_counts.get(usage, 0) + 1
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    per_class = {split: {i: 0 for i in EMOTION_IDS} for split in SPLITS}
    soft_present = 0

    # Split attribution needs the image rows; only possible when fer2013.csv is given.
    if fer_rows:
        from .constants import FERS2013_USAGE_TO_SPLIT

        for index, _name, votes in ferplus_rows:
            if index >= len(fer_rows):
                continue
            split = FERS2013_USAGE_TO_SPLIT.get(fer_rows[index][2])
            if split is None:
                continue
            target = majority_target(votes)
            if target.valid:
                per_class[split][target.label_id] += 1  # type: ignore[index]
    for _index, _name, votes in ferplus_rows:
        if any(soft_target(votes)):
            soft_present += 1

    payload = {
        "fer2013_rows": len(fer_rows),
        "fer2013_usage_counts": usage_counts,
        "fer2013_emotion_counts": {str(k): v for k, v in sorted(emotion_counts.items())},
        "ferplus_rows": len(ferplus_rows),
        "ferplus_blank_names": ferplus_report.blank_names,
        "ferplus_duplicate_names": ferplus_report.duplicate_names,
        "ferplus_vote_sum_anomalies": len(ferplus_report.vote_sum_anomalies),
        "rows_with_a_soft_distribution": soft_present,
        "majority_label_counts": {
            split: {str(k): v for k, v in sorted(c.items())} for split, c in per_class.items()
        },
        "emotions": dict(zip(EMOTION_IDS, EMOTIONS)),
        "vote_columns": list(VOTE_COLUMNS),
        "expected_total_images": TOTAL_IMAGES,
        "row_counts_line_up": len(fer_rows) == len(ferplus_rows) == TOTAL_IMAGES
        if fer_rows
        else None,
    }

    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"fer2013.csv      : {len(fer_rows)} rows  {usage_counts}")
        print(f"fer2013new.csv   : {len(ferplus_rows)} rows")
        print(f"  blank names    : {ferplus_report.blank_names}")
        print(f"  duplicate names: {len(ferplus_report.duplicate_names)} names")
        print(f"  vote anomalies : {len(ferplus_report.vote_sum_anomalies)}")
        print(f"  soft targets   : {soft_present}")
        for split in SPLITS:
            counts = per_class[split]
            total = sum(counts.values())
            pairs = ", ".join(f"{EMOTIONS[k]}={v}" for k, v in sorted(counts.items()) if v)
            print(f"  {split:<5} majority labels {total:>6}  {pairs}")
        if payload["row_counts_line_up"] is not None:
            status = "OK" if payload["row_counts_line_up"] else "MISMATCH"
            print(f"row counts line up: {status}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.ferplus is None:
        parser.error("--ferplus is required")
    if args.fer2013 is None and not args.inspect:
        parser.error("--fer2013 is required unless --inspect is used")

    if args.inspect:
        try:
            return _inspect(args, args.json)
        except FerPlusError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.out is None:
        parser.error("--out is required")

    official_paths = None
    if args.official_labels:
        root = Path(args.official_labels)
        official_paths = _find_label_files(root) or None
        if official_paths is None:
            print(
                f"warning: no label.csv files found under {root}; "
                "skipping the label-source comparison",
                file=sys.stderr,
            )

    options = PrepOptions(
        out_dir=args.out,
        target_mode=args.target,
        write_images=not args.no_images,
        include_unlabeled=args.include_unlabeled,
        limit=args.limit,
        overwrite=args.overwrite,
    )

    try:
        stats = run_preprocessing(
            args.fer2013,
            args.ferplus,
            options,
            official_label_paths=official_paths,
        )
    except FerPlusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report_path = Path(args.out) / "reports" / "validation.json"
    if args.json and report_path.is_file():
        print(report_path.read_text(encoding="utf-8"))
    else:
        print(f"rows seen : {stats.rows_seen}")
        print(f"written   : {stats.written}")
        print(f"skipped   : {stats.skipped}")
        for split in SPLITS:
            counts = stats.per_split[split]
            pairs = ", ".join(
                f"{class_folder_name(k)}={v}" for k, v in sorted(counts.items())
            )
            print(f"  {split:<5} {sum(counts.values()):>6}  {pairs}")
        print(f"contempt  : {stats.contempt_count} labels")
        print(f"split totals match FER2013: {stats.counts_match_fer2013()}")
        if stats.skip_reasons:
            print("skip reasons:")
            for reason, count in sorted(stats.skip_reasons.items(), key=lambda kv: -kv[1]):
                print(f"  {reason}: {count}")
        print(f"report    : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
